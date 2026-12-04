//! What every technique draws with: the device, the frame's targets, the per-frame uniforms and
//! the GPU timer.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// Linear radiance, before exposure: what techniques draw into.
pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Reverse Z: 1 at the near plane, 0 at infinity (cleared to 0, compare with Greater).
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// The picture as shown and captured: exposed, tonemapped, gamma 2.2 (the desktop's resolve).
pub const LDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub const NEAR: f32 = 0.1;

pub struct Targets {
    pub width: u32,
    pub height: u32,
    pub hdr: wgpu::Texture,
    pub hdr_view: wgpu::TextureView,
    pub depth: wgpu::Texture,
    pub depth_view: wgpu::TextureView,
    pub ldr: wgpu::Texture,
    pub ldr_view: wgpu::TextureView,
}

impl Targets {
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let make = |label: &str, format: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let rt = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let hdr = make("hdr", HDR_FORMAT, rt | wgpu::TextureUsages::COPY_SRC);
        let depth = make("depth", DEPTH_FORMAT, rt | wgpu::TextureUsages::COPY_SRC);
        let ldr = make("ldr", LDR_FORMAT, rt | wgpu::TextureUsages::COPY_SRC);
        Targets {
            width,
            height,
            hdr_view: hdr.create_view(&Default::default()),
            depth_view: depth.create_view(&Default::default()),
            ldr_view: ldr.create_view(&Default::default()),
            hdr,
            depth,
            ldr,
        }
    }
}

/// The scene's light and exposure (pack.json "light": the desktop's defaults for the biome).
#[derive(Clone, Copy, Debug)]
pub struct Light {
    /// unit vector towards the sun
    pub sun_dir: Vec3,
    pub sun_intensity: f32,
    pub exposure: f32,
    /// aerial perspective strength (1 = a clear day)
    pub haze: f32,
}

impl Light {
    pub fn new(azimuth_deg: f32, elevation_deg: f32, sun_intensity: f32, exposure: f32, haze: f32) -> Self {
        let (az, el) = (azimuth_deg.to_radians(), elevation_deg.to_radians());
        // (main.rs: the sun from its azimuth and elevation)
        Light { sun_dir: Vec3::new(el.cos() * az.sin(), el.sin(), -el.cos() * az.cos()).normalize(), sun_intensity, exposure, haze }
    }
}

/// A camera as the benchmark gives it: position, yaw and pitch in degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
}

/// This frame's camera, worked out once for everyone.
#[derive(Clone, Copy, Debug)]
pub struct FrameInfo {
    /// frames drawn since the technique started
    pub index: u32,
    /// frames the camera has not moved (0 on the first frame of a new view)
    pub still: u32,
    pub cam: Camera,
    pub right: Vec3,
    pub up: Vec3,
    pub fwd: Vec3,
    pub tan_half_fov: f32,
    pub aspect: f32,
    /// angle one pixel covers (rad): 2 tan(fov / 2) / height
    pub pixel_angle: f32,
    /// world -> clip
    pub view_proj: Mat4,
    /// (world - camera position) -> clip: what shaders use, to keep precision far from the origin
    pub view_proj_rel: Mat4,
    /// last frame's (world - last camera position) -> clip, and that position
    pub prev_view_proj_rel: Mat4,
    pub prev_pos: Vec3,
    /// the frustum's left, right, bottom, top and near planes in world space: a point p is inside
    /// when dot(plane.xyz, p) + plane.w >= 0 for all five (no far plane: the projection is infinite)
    pub planes: [Vec4; 5],
    pub viewing_gap: [f32; 4],
}

impl FrameInfo {
    pub fn new(cam: Camera, fov_y_deg: f32, width: u32, height: u32, index: u32, still: u32, prev: Option<&FrameInfo>) -> Self {
        let (yaw, pitch) = (cam.yaw.to_radians(), cam.pitch.to_radians());
        // (the desktop's Camera::basis)
        let fwd = Vec3::new(yaw.sin() * pitch.cos(), pitch.sin(), -yaw.cos() * pitch.cos());
        let right = fwd.cross(Vec3::Y).normalize();
        let up = right.cross(fwd);
        let aspect = width as f32 / height as f32;
        let fov = fov_y_deg.to_radians();
        let proj = Mat4::perspective_infinite_reverse_rh(fov, aspect, NEAR);
        let view_rel = Mat4::look_to_rh(Vec3::ZERO, fwd, up);
        let view_proj_rel = proj * view_rel;
        let view_proj = view_proj_rel * Mat4::from_translation(-cam.pos);
        let r = |i: usize| view_proj.row(i);
        let norm = |p: Vec4| p / p.truncate().length();
        let planes = [norm(r(3) + r(0)), norm(r(3) - r(0)), norm(r(3) + r(1)), norm(r(3) - r(1)), norm(r(3) - r(2))];
        FrameInfo {
            index,
            still,
            cam,
            right,
            up,
            fwd,
            tan_half_fov: (fov * 0.5).tan(),
            aspect,
            pixel_angle: 2.0 * (fov * 0.5).tan() / height as f32,
            view_proj,
            view_proj_rel,
            prev_view_proj_rel: prev.map_or(view_proj_rel, |p| p.view_proj_rel),
            prev_pos: prev.map_or(cam.pos, |p| p.cam.pos),
            planes,
            viewing_gap: [0.0; 4],
        }
    }

    pub fn gap_hides(&self, position: Vec3, reach: f32) -> bool {
        let [x, z, half, max_distance] = self.viewing_gap;
        if max_distance <= 0.0 { return false; }
        let offset = position - self.cam.pos;
        let distance = offset.x.hypot(offset.z);
        distance <= max_distance && (distance <= reach.max(0.5) ||
            offset.x * x + offset.z * z >= distance * (half + (reach / distance).clamp(0.0, 1.0).asin()).cos())
    }

    /// Is the sphere at least partly inside the frustum?
    pub fn sphere_visible(&self, centre: Vec3, radius: f32) -> bool {
        self.planes.iter().all(|p| p.truncate().dot(centre) + p.w >= -radius)
    }

    /// Is the box at least partly inside the frustum? (conservative)
    pub fn box_visible(&self, lo: Vec3, hi: Vec3) -> bool {
        self.planes.iter().all(|p| {
            let n = p.truncate();
            let far = Vec3::new(if n.x >= 0.0 { hi.x } else { lo.x }, if n.y >= 0.0 { hi.y } else { lo.y }, if n.z >= 0.0 { hi.z } else { lo.z });
            n.dot(far) + p.w >= 0.0
        })
    }
}

/// The uniform block every shader gets (`Frame` in shaders/common.wgsl: keep the two in step).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct FrameUniform {
    pub view_proj: [[f32; 4]; 4],
    pub prev_view_proj: [[f32; 4]; 4],
    pub cam_pos: [f32; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    pub cam_fwd: [f32; 4],
    pub prev_cam_pos: [f32; 4],
    pub sun_dir: [f32; 4],
    pub params: [f32; 4],
    pub size: [f32; 4],
    pub counters: [u32; 4],
    pub viewing_gap: [f32; 4],
    pub weather: [f32; 4],
    pub style: [u32; 4],
}

impl FrameUniform {
    pub fn new(f: &FrameInfo, light: &Light, width: u32, height: u32, forest_radius: f32, terrain_half: f32, plants: u32, debug: u32) -> Self {
        let v4 = |v: Vec3, w: f32| [v.x, v.y, v.z, w];
        FrameUniform {
            view_proj: f.view_proj_rel.to_cols_array_2d(),
            prev_view_proj: f.prev_view_proj_rel.to_cols_array_2d(),
            cam_pos: v4(f.cam.pos, f.tan_half_fov),
            cam_right: v4(f.right, f.aspect),
            cam_up: v4(f.up, f.pixel_angle),
            cam_fwd: v4(f.fwd, NEAR),
            prev_cam_pos: v4(f.prev_pos, 0.0),
            sun_dir: v4(light.sun_dir, light.sun_intensity),
            params: [light.exposure, light.haze, forest_radius, terrain_half],
            size: [width as f32, height as f32, 1.0 / width as f32, 1.0 / height as f32],
            counters: [f.index, f.still, plants, debug],
            viewing_gap: [0.0; 4],
            weather: [0.0; 4],
            style: [0; 4],
        }
    }
}

/// One frame's GPU time: from the start of its first timed pass to the end of its last, and each
/// timed pass on its own.
#[derive(Clone, Debug)]
pub struct GpuSample {
    pub frame: u32,
    pub total_ms: f64,
    pub spans: Vec<(String, f64)>,
}

const MAX_SPANS: u32 = 24;

/// GPU timing with timestamp queries. WebGPU writes timestamps only at the start and the end of
/// a pass, so a technique asks the timer for the `timestamp_writes` of each of its passes
/// (`render`, `compute`); a frame's GPU time is then the time from the start of its first timed
/// pass (the harness's environment pass) to the end of its last (the harness's present pass),
/// with everything between counted, timed or not. Without the `timestamp-query` feature the
/// methods return None and no GPU time is reported.
pub struct Timer {
    set: Option<wgpu::QuerySet>,
    resolve: Option<wgpu::Buffer>,
    next: Cell<u32>,
    labels: RefCell<Vec<String>>,
    free: Rc<RefCell<Vec<wgpu::Buffer>>>,
    in_flight: Rc<Cell<u32>>,
    pub samples: Rc<RefCell<Vec<GpuSample>>>,
}

impl Timer {
    pub fn new(device: &wgpu::Device, enabled: bool) -> Self {
        let (set, resolve) = if enabled {
            (
                Some(device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("timer"), ty: wgpu::QueryType::Timestamp, count: MAX_SPANS * 2 })),
                Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("timer resolve"),
                    size: MAX_SPANS as u64 * 16,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })),
            )
        } else {
            (None, None)
        };
        Timer { set, resolve, next: Cell::new(0), labels: RefCell::new(Vec::new()), free: Default::default(), in_flight: Default::default(), samples: Default::default() }
    }

    pub fn enabled(&self) -> bool {
        self.set.is_some()
    }

    fn slot(&self, label: &str) -> Option<(&wgpu::QuerySet, u32)> {
        let set = self.set.as_ref()?;
        let k = self.next.get();
        if k >= MAX_SPANS {
            return None;
        }
        self.next.set(k + 1);
        self.labels.borrow_mut().push(label.to_string());
        Some((set, k * 2))
    }

    /// `timestamp_writes` for a render pass of this frame, reported under `label`.
    pub fn render(&self, label: &str) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        self.slot(label).map(|(query_set, i)| wgpu::RenderPassTimestampWrites { query_set, beginning_of_pass_write_index: Some(i), end_of_pass_write_index: Some(i + 1) })
    }

    /// `timestamp_writes` for a compute pass of this frame, reported under `label`.
    pub fn compute(&self, label: &str) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        self.slot(label).map(|(query_set, i)| wgpu::ComputePassTimestampWrites { query_set, beginning_of_pass_write_index: Some(i), end_of_pass_write_index: Some(i + 1) })
    }

    pub(crate) fn begin_frame(&self) {
        self.next.set(0);
        self.labels.borrow_mut().clear();
    }

    /// Resolve this frame's timestamps into a readback buffer (call once all passes are encoded).
    pub(crate) fn resolve(&self, device: &wgpu::Device, enc: &mut wgpu::CommandEncoder) -> Option<(wgpu::Buffer, Vec<String>)> {
        let (set, resolve) = (self.set.as_ref()?, self.resolve.as_ref()?);
        let n = self.next.get();
        if n == 0 || self.in_flight.get() >= 32 {
            return None;
        }
        let buf = self.free.borrow_mut().pop().unwrap_or_else(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("timer readback"),
                size: MAX_SPANS as u64 * 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        enc.resolve_query_set(set, 0..n * 2, resolve, 0);
        enc.copy_buffer_to_buffer(resolve, 0, &buf, 0, n as u64 * 16);
        Some((buf, self.labels.borrow().clone()))
    }

    /// Read the resolved timestamps back (call after the frame's commands were submitted).
    pub(crate) fn read_back(&self, pending: Option<(wgpu::Buffer, Vec<String>)>, frame: u32) {
        let Some((buf, labels)) = pending else { return };
        let (free, in_flight, samples) = (self.free.clone(), self.in_flight.clone(), self.samples.clone());
        in_flight.set(in_flight.get() + 1);
        let b = buf.clone();
        buf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            in_flight.set(in_flight.get() - 1);
            if res.is_err() {
                return;
            }
            {
                let Ok(data) = b.slice(..labels.len() as u64 * 16).get_mapped_range() else { return };
                let t: Vec<u64> = data.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
                // nanoseconds (WebGPU's timestamps); a pass with no time recorded reads 0
                let ok: Vec<(usize, u64, u64)> = (0..labels.len()).map(|k| (k, t[k * 2], t[k * 2 + 1])).filter(|s| s.1 != 0 && s.2 >= s.1).collect();
                if let (Some(first), Some(last)) = (ok.iter().map(|s| s.1).min(), ok.iter().map(|s| s.2).max()) {
                    samples.borrow_mut().push(GpuSample {
                        frame,
                        total_ms: (last - first) as f64 * 1e-6,
                        spans: ok.iter().map(|s| (labels[s.0].clone(), (s.2 - s.1) as f64 * 1e-6)).collect(),
                    });
                }
            }
            b.unmap();
            free.borrow_mut().push(b);
        });
    }
}

/// The device and what is drawn into: handed to every technique.
pub struct Ctx {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub features: wgpu::Features,
    pub limits: wgpu::Limits,
    pub targets: Targets,
    /// the `Frame` uniform block (shaders/common.wgsl), written by the harness before each frame
    pub frame_buffer: wgpu::Buffer,
    pub timer: Timer,
    pub light: Light,
    pub fov_y_deg: f32,
}

impl Ctx {
    /// A shader module from WGSL source with shaders/common.wgsl in front of it: the `Frame`
    /// block's type, the sky, the haze, the plant lighting and the octahedral mappings.
    pub fn shader(&self, label: &str, source: &str) -> wgpu::ShaderModule {
        let full = format!("{}\n{}", include_str!("shaders/common.wgsl"), source);
        self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(full.into()) })
    }

    /// A buffer filled with `data`, written in pieces (a single write of several hundred
    /// megabytes can fail in the browser).
    pub fn buffer_with(&self, label: &str, usage: wgpu::BufferUsages, data: &[u8]) -> wgpu::Buffer {
        let size = (data.len() as u64).div_ceil(4).max(1) * 4;
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        const PIECE: usize = 32 << 20;
        let whole = data.len() / 4 * 4;
        for (k, piece) in data[..whole].chunks(PIECE).enumerate() {
            self.queue.write_buffer(&buf, (k * PIECE) as u64, piece);
        }
        if whole < data.len() {
            let mut tail = [0u8; 4];
            tail[..data.len() - whole].copy_from_slice(&data[whole..]);
            self.queue.write_buffer(&buf, whole as u64, &tail);
        }
        buf
    }

    /// The colour attachment of a pass that draws on what is already in the HDR target.
    pub fn hdr_attachment(&self) -> wgpu::RenderPassColorAttachment<'_> {
        wgpu::RenderPassColorAttachment { view: &self.targets.hdr_view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } }
    }

    /// The depth attachment of a pass that tests against and writes the frame's depth.
    pub fn depth_attachment(&self) -> wgpu::RenderPassDepthStencilAttachment<'_> {
        wgpu::RenderPassDepthStencilAttachment {
            view: &self.targets.depth_view,
            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
            stencil_ops: None,
        }
    }

    /// Depth state for geometry drawn into the frame's reverse-Z depth.
    pub fn depth_state(&self) -> wgpu::DepthStencilState {
        wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Greater),
            stencil: Default::default(),
            bias: Default::default(),
        }
    }
}
