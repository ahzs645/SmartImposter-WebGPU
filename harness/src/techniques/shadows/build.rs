//! The structures the shadow rays walk, built from the plants' boxes: the 2.5D grid (on the CPU
//! here in WASM, or in compute passes: `GpuGrid`) and, for comparison, a linear BVH.

use super::{now_ms, Instance, Opts, Params};
use crate::gpu::Ctx;
use crate::pack::{variant_of, Variant};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// How far a plant's footprint is widened (m): a ray that enters a box exactly on a cell's edge
/// must find the plant listed on whichever side the walk puts it.
const MARGIN: f32 = 0.05;

/// The plants' boxes in the world, worked out on demand from the records (16 million of them
/// kept in memory would be 386 MB).
pub struct Boxes<'a> {
    inst: &'a [Instance],
    variants: &'a [Variant],
}

pub fn plant_boxes<'a>(inst: &'a [Instance], variants: &'a [Variant]) -> Boxes<'a> {
    Boxes { inst, variants }
}

impl Boxes<'_> {
    pub fn len(&self) -> usize {
        self.inst.len()
    }

    /// Plant `i`'s box: lowest and highest corner. From the packed yaw and scale, as the shaders
    /// read them, so the box is the one the ray is tested against.
    pub fn get(&self, i: usize) -> ([f32; 3], [f32; 3]) {
        let p = &self.inst[i];
        let v = &self.variants[variant_of(p.data)];
        let yaw = (p.yaw_scale & 0xFFFF) as f32 * (std::f32::consts::TAU / 65536.0);
        let packed = (p.yaw_scale >> 16) as f32 * (4.0 / 65535.0);
        let [width, height] = if p.size[0] > 0.0 { p.size } else { [packed; 2] };
        if p.tilt != [0, 0] {
            // lying on a slope: the sphere around its base that holds the box however it is turned
            let far = v.bmin.abs().max(v.bmax.abs()).length() * width.max(height) + MARGIN;
            return ([p.pos[0] - far, p.pos[1] - far, p.pos[2] - far], [p.pos[0] + far, p.pos[1] + far, p.pos[2] + far]);
        }
        let (s, c) = yaw.sin_cos();
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        for (px, pz) in [(v.bmin.x, v.bmin.z), (v.bmax.x, v.bmin.z), (v.bmin.x, v.bmax.z), (v.bmax.x, v.bmax.z)] {
            // (plant -> world: x axis (c, 0, -s), z axis (s, 0, c))
            let (wx, wz) = (c * px + s * pz, -s * px + c * pz);
            lo = [lo[0].min(wx), lo[1].min(wz)];
            hi = [hi[0].max(wx), hi[1].max(wz)];
        }
        (
            [p.pos[0] + lo[0] * width - MARGIN, p.pos[1] + v.bmin.y * height - MARGIN, p.pos[2] + lo[1] * width - MARGIN],
            [p.pos[0] + hi[0] * width + MARGIN, p.pos[1] + v.bmax.y * height + MARGIN, p.pos[2] + hi[1] * width + MARGIN],
        )
    }

    /// The square on the ground that holds every box: its corner (x, z) and its side.
    pub fn bounds(&self) -> ([f32; 2], f32) {
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        for i in 0..self.len() {
            let (a, b) = self.get(i);
            lo = [lo[0].min(a[0]), lo[1].min(a[2])];
            hi = [hi[0].max(b[0]), hi[1].max(b[2])];
        }
        if self.len() == 0 {
            return ([0.0; 2], 1.0);
        }
        (lo, (hi[0] - lo[0]).max(hi[1] - lo[1]).max(1.0))
    }
}

/// The 2.5D grid: square cells on the ground, each with the plants whose boxes overlap it, and
/// a pyramid of the highest tree top per cell (level k + 1 is 4 x 4 cells of level k).
pub struct Grid {
    pub n: u32,
    pub cell: f32,
    pub min: [f32; 2],
    /// cell c's plants are `items[start[c]..start[c + 1]]`
    pub start: Vec<u32>,
    pub items: Vec<u32>,
    /// every level's tops, level 0 first (-1e30: nothing there)
    pub hmax: Vec<f32>,
    pub levels: u32,
    pub level_off: [u32; 8],
    pub level_n: [u32; 8],
    pub top: f32,
    pub occupied: u32,
    pub most: u32,
}

pub const NOTHING: f32 = -1.0e30;

impl Grid {
    pub fn build(boxes: &Boxes, cell: f32) -> Grid {
        assert!(boxes.len() <= 1 << 24, "a grid reference holds 24 bits of plant index");
        let (min, side) = boxes.bounds();
        let n = ((side / cell).ceil() as u32).max(1);
        let cells = (n * n) as usize;
        let range = |a: &[f32; 3], b: &[f32; 3]| {
            let at = |v: f32, o: f32| (((v - o) / cell).floor() as i64).clamp(0, n as i64 - 1) as usize;
            (at(a[0], min[0]), at(b[0], min[0]), at(a[2], min[1]), at(b[2], min[1]))
        };
        let mut start = vec![0u32; cells + 1];
        let mut hmax = vec![NOTHING; cells];
        let mut top = NOTHING;
        for i in 0..boxes.len() {
            let (a, b) = boxes.get(i);
            let (x0, x1, z0, z1) = range(&a, &b);
            top = top.max(b[1]);
            for z in z0..=z1 {
                for x in x0..=x1 {
                    let c = z * n as usize + x;
                    start[c] += 1;
                    hmax[c] = hmax[c].max(b[1]);
                }
            }
        }
        let (mut total, mut occupied, mut most) = (0u32, 0u32, 0u32);
        for c in start.iter_mut().take(cells) {
            occupied += (*c > 0) as u32;
            most = most.max(*c);
            total += *c;
            *c = total;
        }
        start[cells] = total;
        // (backwards, so that each cell's list comes out in the plants' order)
        let mut items = vec![0u32; total as usize];
        for i in (0..boxes.len()).rev() {
            let (a, b) = boxes.get(i);
            let (x0, x1, z0, z1) = range(&a, &b);
            for z in z0..=z1 {
                for x in x0..=x1 {
                    let c = z * n as usize + x;
                    start[c] -= 1;
                    // (the top byte: how far this plant's top is under the cell's, in quarter
                    // metres, rounded down; the shader passes over a plant wholly under the ray)
                    let under = (((hmax[c] - b[1]) / 0.25).floor().clamp(0.0, 255.0)) as u32;
                    items[start[c] as usize] = i as u32 | under << 24;
                }
            }
        }

        let (mut level_off, mut level_n) = ([0u32; 8], [0u32; 8]);
        level_n[0] = n;
        let mut levels = 1;
        while levels < 8 && level_n[levels - 1] > 1 {
            let (pn, po) = (level_n[levels - 1] as usize, level_off[levels - 1] as usize);
            let m = pn.div_ceil(4);
            level_off[levels] = hmax.len() as u32;
            level_n[levels] = m as u32;
            let mut next = vec![NOTHING; m * m];
            for z in 0..pn {
                for x in 0..pn {
                    let k = (z / 4) * m + x / 4;
                    next[k] = next[k].max(hmax[po + z * pn + x]);
                }
            }
            hmax.extend_from_slice(&next);
            levels += 1;
        }
        Grid { n, cell, min, start, items, hmax, levels: levels as u32, level_off, level_n, top, occupied, most }
    }

    pub fn params(&self, p: &mut Params, start_level: i32) {
        p.grid = [self.min[0], self.min[1], self.cell, self.top];
        let top = self.levels - 1;
        p.dims[0] = self.levels;
        p.dims[1] = if start_level < 0 { top } else { (start_level as u32).min(top) };
        for k in 0..8 {
            p.level_off[k / 4][k % 4] = self.level_off[k];
            p.level_n[k / 4][k % 4] = self.level_n[k];
        }
    }
}

/// A linear BVH over the plants' boxes: sorted along a Morton curve on the ground, split where
/// the codes' highest differing bit changes (Karras 2012's tree, built top down here), the nodes
/// laid out depth first with a skip link so a ray walks them without a stack.
pub struct Bvh {
    /// per node 8 words: box min (3 x f32 bits), skip; box max (3 x f32 bits), leaf
    /// (count << 27 | first item, 0 for an inner node)
    pub nodes: Vec<u32>,
    pub items: Vec<u32>,
}

fn spread16(v: u32) -> u32 {
    let mut x = v & 0xFFFF;
    x = (x | x << 8) & 0x00FF00FF;
    x = (x | x << 4) & 0x0F0F0F0F;
    x = (x | x << 2) & 0x33333333;
    (x | x << 1) & 0x55555555
}

impl Bvh {
    pub fn build(boxes: &Boxes, leaf: u32) -> Bvh {
        let (min, side) = boxes.bounds();
        let mut keys: Vec<u64> = (0..boxes.len())
            .map(|i| {
                let (a, b) = boxes.get(i);
                let q = |v: f32, o: f32| (((v - o) / side).clamp(0.0, 1.0) * 65535.0) as u32;
                let code = spread16(q(0.5 * (a[0] + b[0]), min[0])) | spread16(q(0.5 * (a[2] + b[2]), min[1])) << 1;
                (code as u64) << 32 | i as u64
            })
            .collect();
        keys.sort_unstable();
        let mut bvh = Bvh { nodes: Vec::with_capacity(keys.len() / leaf.max(1) as usize * 12), items: keys.iter().map(|k| *k as u32).collect() };
        if !keys.is_empty() {
            bvh.node(boxes, &keys, 0, keys.len(), leaf as usize);
        }
        bvh
    }

    fn node(&mut self, boxes: &Boxes, keys: &[u64], a: usize, b: usize, leaf: usize) -> ([f32; 3], [f32; 3]) {
        let at = self.nodes.len();
        self.nodes.extend_from_slice(&[0; 8]);
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        let mut grow = |l: &[f32; 3], h: &[f32; 3]| {
            for k in 0..3 {
                lo[k] = lo[k].min(l[k]);
                hi[k] = hi[k].max(h[k]);
            }
        };
        let mut leaf_bits = 0u32;
        if b - a <= leaf {
            for k in a..b {
                let (l, h) = boxes.get(keys[k] as u32 as usize);
                grow(&l, &h);
            }
            leaf_bits = ((b - a) as u32) << 27 | a as u32;
        } else {
            let (first, last) = ((keys[a] >> 32) as u32, (keys[b - 1] >> 32) as u32);
            let mid = if first == last {
                (a + b) / 2
            } else {
                let bit = 31 - (first ^ last).leading_zeros();
                a + keys[a..b].partition_point(|k| ((*k >> 32) as u32 >> bit) & 1 == 0)
            };
            let (l, h) = self.node(boxes, keys, a, mid, leaf);
            grow(&l, &h);
            let (l, h) = self.node(boxes, keys, mid, b, leaf);
            grow(&l, &h);
        }
        let skip = (self.nodes.len() / 8) as u32;
        self.nodes[at..at + 8].copy_from_slice(&[lo[0].to_bits(), lo[1].to_bits(), lo[2].to_bits(), skip, hi[0].to_bits(), hi[1].to_bits(), hi[2].to_bits(), leaf_bits]);
        (lo, hi)
    }
}

/// The grid built on the GPU, in compute passes, every frame: what a rebuild costs
/// (build.wgsl). With `window`, the grid is a square of that side around the camera instead of
/// the whole forest, moved with it in whole cells.
pub struct GpuGrid {
    pub cell_start: wgpu::Buffer,
    pub cell_items: wgpu::Buffer,
    pub cell_hmax: wgpu::Buffer,
    clears: Vec<wgpu::Buffer>,
    main: wgpu::Buffer,
    binds: Vec<wgpu::BindGroup>,
    passes: [wgpu::ComputePipeline; 4],
    n: u32,
    plants: u32,
    cell: f32,
    window: f32,
    min: [f32; 2],
    top: f32,
    level_off: [u32; 8],
    level_n: [u32; 8],
    levels: u32,
    total_read: wgpu::Buffer,
    total_buf: wgpu::Buffer,
    busy: Rc<Cell<bool>>,
    copied: bool,
    seen: Rc<RefCell<u32>>,
    capacity: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BuildUniform {
    grid: [f32; 4],
    dims: [u32; 4],
    lv: [u32; 4],
}

impl GpuGrid {
    #[allow(clippy::too_many_arguments)]
    pub fn new(ctx: &Ctx, opts: &Opts, boxes: &Boxes, instances: &wgpu::Buffer, infos: &wgpu::Buffer, params: &mut Params, facts: &mut Vec<(String, f64)>) -> Self {
        let d = &ctx.device;
        let cell = opts.cell;
        let (whole_min, side) = boxes.bounds();
        let window = opts.window;
        let n = (((if window > 0.0 { window } else { side }) / cell).ceil() as u32).max(1);
        // how many references the list must hold, and the forest's highest top: once, on the CPU
        let t0 = now_ms();
        let (mut capacity, mut top) = (0u64, NOTHING);
        for i in 0..boxes.len() {
            let (a, b) = boxes.get(i);
            let span = |lo: f32, hi: f32| ((hi / cell).floor() - (lo / cell).floor()) as u64 + 1;
            capacity += span(a[0] - whole_min[0], b[0] - whole_min[0]) * span(a[2] - whole_min[1], b[2] - whole_min[1]);
            top = top.max(b[1]);
        }
        // (a moved window cuts cells elsewhere: room for one more reference per plant each way)
        let capacity = (capacity + if window > 0.0 { 3 * boxes.len() as u64 } else { 0 }).min(u32::MAX as u64 / 4) as u32;
        facts.push(("reference count on the CPU, ms".into(), now_ms() - t0));

        let (mut level_off, mut level_n) = ([0u32; 8], [0u32; 8]);
        level_n[0] = n;
        let mut levels = 1usize;
        let mut tops = n * n;
        while levels < 8 && level_n[levels - 1] > 1 {
            level_n[levels] = level_n[levels - 1].div_ceil(4);
            level_off[levels] = tops;
            tops += level_n[levels] * level_n[levels];
            levels += 1;
        }
        let cells = (n * n) as u64;
        let make = |label: &str, words: u64, extra: wgpu::BufferUsages| d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: words.max(4) * 4, usage: wgpu::BufferUsages::STORAGE | extra, mapped_at_creation: false });
        let none = wgpu::BufferUsages::empty();
        let copy = wgpu::BufferUsages::COPY_DST;
        let counts = make("grid counts", cells, copy);
        let cell_tops = make("grid tops", cells, copy);
        let cursor = make("grid cursors", cells, copy);
        let total_buf = make("grid total", 4, copy | wgpu::BufferUsages::COPY_SRC);
        let cell_start = make("grid cell starts", cells * 2, none);
        let cell_items = make("grid tree references", capacity as u64, none);
        let cell_hmax = make("grid cell tops", tops as u64, none);
        let total_read = d.create_buffer(&wgpu::BufferDescriptor { label: Some("grid total readback"), size: 16, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        facts.push(("grid cells per side".into(), n as f64));
        facts.push(("grid levels".into(), levels as f64));
        facts.push(("grid reference capacity".into(), capacity as f64));
        facts.push(("grid megabytes".into(), (cells * 8 + capacity as u64 * 4 + tops as u64 * 4) as f64 / 1e6));
        facts.push(("grid build scratch megabytes".into(), (cells * 12) as f64 / 1e6));

        let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grid build"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, wgpu::BufferBindingType::Uniform),
                entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                entry(3, rw),
                entry(4, rw),
                entry(5, rw),
                entry(6, rw),
                entry(7, rw),
                entry(8, rw),
                entry(9, rw),
            ],
        });
        // one uniform block for the plants' passes and one per level of the pyramid
        let block = |k: usize| BuildUniform {
            grid: [whole_min[0], whole_min[1], cell, MARGIN],
            dims: [n, boxes.len() as u32, 0, 0],
            lv: if k == 0 { [0; 4] } else { [level_off[k - 1], level_n[k - 1], level_off[k], level_n[k]] },
        };
        let uniforms: Vec<wgpu::Buffer> = (0..levels).map(|k| ctx.buffer_with("grid build", wgpu::BufferUsages::UNIFORM, bytemuck::bytes_of(&block(k)))).collect();
        let binds = uniforms
            .iter()
            .map(|u| {
                fn b(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
                    wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() }
                }
                d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("grid build"),
                    layout: &layout,
                    entries: &[b(0, u), b(1, infos), b(2, instances), b(3, &counts), b(4, &cell_tops), b(5, &cursor), b(6, &total_buf), b(7, &cell_start), b(8, &cell_items), b(9, &cell_hmax)],
                })
            })
            .collect();
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("grid build"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let module = ctx.shader("grid build", include_str!("build.wgsl"));
        let passes = ["count", "allot", "fill", "pyramid"].map(|name| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(name), layout: Some(&pl), module: &module, entry_point: Some(name), compilation_options: Default::default(), cache: None })
        });
        let mut g = GpuGrid {
            cell_start,
            cell_items,
            cell_hmax,
            clears: vec![counts, cell_tops, cursor, total_buf.clone()],
            main: uniforms[0].clone(),
            binds,
            passes,
            n,
            plants: boxes.len() as u32,
            cell,
            window,
            min: whole_min,
            top,
            level_off,
            level_n,
            levels: levels as u32,
            total_read,
            total_buf,
            busy: Default::default(),
            copied: false,
            seen: Default::default(),
            capacity,
        };
        g.params(params, opts.start);
        g
    }

    fn params(&mut self, p: &mut Params, start_level: i32) {
        p.grid = [self.min[0], self.min[1], self.cell, self.top];
        let top = self.levels - 1;
        p.dims[0] = self.levels;
        p.dims[1] = if start_level < 0 { top } else { (start_level as u32).min(top) };
        for k in 0..8 {
            p.level_off[k / 4][k % 4] = self.level_off[k];
            p.level_n[k / 4][k % 4] = self.level_n[k];
        }
    }

    /// This frame's rebuild. Returns true when the grid moved (the caller's `Params` changed).
    pub fn encode(&mut self, ctx: &Ctx, enc: &mut wgpu::CommandEncoder, cam: glam::Vec3, params: &mut Params) -> bool {
        // the count of the frame before last, now that it has been submitted
        if self.copied && !self.busy.get() {
            self.busy.set(true);
            self.copied = false;
            let (busy, seen, read) = (self.busy.clone(), self.seen.clone(), self.total_read.clone());
            self.total_read.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                if res.is_ok() {
                    if let Ok(data) = read.slice(..).get_mapped_range() {
                        *seen.borrow_mut() = u32::from_le_bytes(data[..4].try_into().unwrap());
                    }
                    read.unmap();
                }
                busy.set(false);
            });
        }
        let mut moved = false;
        if self.window > 0.0 {
            // the window's corner on whole cells
            let half = 0.5 * self.n as f32 * self.cell;
            let min = [((cam.x - half) / self.cell).round() * self.cell, ((cam.z - half) / self.cell).round() * self.cell];
            if min != self.min {
                self.min = min;
                moved = true;
                params.grid[0] = min[0];
                params.grid[1] = min[1];
                ctx.queue.write_buffer(&self.main, 0, bytemuck::bytes_of(&BuildUniform { grid: [min[0], min[1], self.cell, MARGIN], dims: [self.n, self.plants, 0, 0], lv: [0; 4] }));
            }
        }
        for b in &self.clears {
            enc.clear_buffer(b, 0, None);
        }
        let plant_groups = self.plants.div_ceil(256);
        let cell_groups = self.n.div_ceil(16);
        for (k, (x, y)) in [(plant_groups, 1), (cell_groups, cell_groups), (plant_groups, 1)].into_iter().enumerate() {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("grid build"), timestamp_writes: ctx.timer.compute(["grid count", "grid allot", "grid fill"][k]) });
            pass.set_pipeline(&self.passes[k]);
            pass.set_bind_group(0, &self.binds[0], &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("grid pyramid"), timestamp_writes: ctx.timer.compute("grid pyramid") });
            pass.set_pipeline(&self.passes[3]);
            for k in 1..self.levels as usize {
                pass.set_bind_group(0, &self.binds[k], &[]);
                let groups = self.level_n[k].div_ceil(16);
                pass.dispatch_workgroups(groups, groups, 1);
            }
        }
        if !self.busy.get() {
            enc.copy_buffer_to_buffer(&self.total_buf, 0, &self.total_read, 0, 16);
            self.copied = true;
        }
        moved
    }

    pub fn stats(&self) -> Vec<(String, f64)> {
        let seen = *self.seen.borrow();
        vec![("grid tree references (built on the GPU)".into(), seen as f64), ("grid references over capacity".into(), seen.saturating_sub(self.capacity) as f64)]
    }
}
