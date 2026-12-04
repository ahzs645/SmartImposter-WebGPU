//! The web pack as the export tool writes it (HARNESS.md, "Pack format"): plants, terrain and
//! a benchmark forest, parsed from the fetched files. All little-endian.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn f32_at(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn vec3_at(b: &[u8], o: usize) -> Vec3 {
    Vec3::new(f32_at(b, o), f32_at(b, o + 4), f32_at(b, o + 8))
}
fn text_at(b: &[u8], o: usize, n: usize) -> String {
    let s = &b[o..o + n];
    String::from_utf8_lossy(&s[..s.iter().position(|&c| c == 0).unwrap_or(n)]).into_owned()
}

/// Plant kinds (the desktop's catalog.rs Kind).
pub const KIND_TREE: u32 = 0;
pub const KIND_SHRUB: u32 = 1;
pub const KIND_PLANT: u32 = 2;
pub const KIND_GRASS: u32 = 3;
pub const KIND_ROCK: u32 = 4;

/// One plant variant: its size, its LOD numbers and the shape of its impostor atlas.
#[derive(Clone, Debug)]
pub struct Variant {
    pub name: String,
    pub species: String,
    pub kind: u32,
    /// its meshes are alpha-tested cards (grass)
    pub alpha_cards: bool,
    pub height: f32,
    /// the desktop's mesh <-> impostor distance is multiplied by this (small plants switch nearer)
    pub lod_scale: f32,
    /// draw distance in metres, 0 = none; the plant dissolves over the last fifth of it
    pub cull: f32,
    pub texel_scale: f32,
    /// the plant's box in its own space (y up, metres, the base at the origin)
    pub bmin: Vec3,
    pub bmax: Vec3,
    /// centre and radius of the box's sphere: the impostor frames look at the centre
    pub center: Vec3,
    pub radius: f32,
    /// half the width and half the height of an impostor frame (m)
    pub frame_half: [f32; 2],
    /// frames per side of the atlas (hemi-octahedral views at the grid's vertices)
    pub grid: u32,
    /// texels per frame at the atlas's level 0: across, up
    pub res: [u32; 2],
    pub mips: u32,
    /// the square frame the crop was cut from (texels)
    pub square: u32,
    pub leaf_tint: [f32; 3],
    pub bark_tint: [f32; 3],
    pub trans_tint: [f32; 3],
    /// mean leaf transmission of an impostor texel, per unit of its albedo (the desktop's
    /// ImpostorInfo.trans: 0.33 x 2 x TRANS_GAIN x the translucency tint)
    pub impostor_trans: [f32; 3],
}

impl Variant {
    /// The impostor shaders' species class (the desktop's ImpostorInfo.bmin.w): 0 a woody plant
    /// (bark and leaves told apart by colour), 1 foliage only (grass, ferns), 2 solid (rocks, logs).
    pub fn class(&self) -> f32 {
        match self.kind {
            KIND_GRASS | KIND_PLANT => 1.0,
            KIND_ROCK => 2.0,
            _ => 0.0,
        }
    }
}

pub fn parse_plants(b: &[u8]) -> Result<Vec<Variant>, String> {
    if b.len() < 16 || &b[..4] != b"SIPL" || u32_at(b, 4) != 1 {
        return Err("plants.bin: not a version 1 SIPL file".into());
    }
    let (count, rec) = (u32_at(b, 8) as usize, u32_at(b, 12) as usize);
    if b.len() < 16 + count * rec {
        return Err("plants.bin is truncated".into());
    }
    Ok((0..count)
        .map(|i| {
            let o = 16 + i * rec;
            let f3 = |at: usize| [f32_at(b, o + at), f32_at(b, o + at + 4), f32_at(b, o + at + 8)];
            Variant {
                name: text_at(b, o, 64),
                species: text_at(b, o + 64, 48),
                kind: u32_at(b, o + 112),
                alpha_cards: u32_at(b, o + 116) != 0,
                height: f32_at(b, o + 120),
                lod_scale: f32_at(b, o + 124),
                cull: f32_at(b, o + 128),
                texel_scale: f32_at(b, o + 132),
                bmin: vec3_at(b, o + 136),
                bmax: vec3_at(b, o + 148),
                center: vec3_at(b, o + 160),
                radius: f32_at(b, o + 172),
                frame_half: [f32_at(b, o + 176), f32_at(b, o + 180)],
                grid: u32_at(b, o + 184),
                res: [u32_at(b, o + 188), u32_at(b, o + 192)],
                mips: u32_at(b, o + 196),
                square: u32_at(b, o + 200),
                leaf_tint: f3(204),
                bark_tint: f3(216),
                trans_tint: f3(228),
                impostor_trans: f3(240),
            }
        })
        .collect())
}

// ------------------------------------------------------------------------------------ atlases

/// One block-compressed image of an atlas file: which image, its level, its size in texels and
/// where its blocks are in the file.
#[derive(Clone, Copy, Debug)]
pub struct AtlasRegion {
    /// 0 albedo + AO (BC3), 1 normal (BC5), 2 depth + coverage (BC5), 3 visibility (BC3, half size)
    pub image: u32,
    pub level: u32,
    pub size: [u32; 2],
    pub offset: usize,
    pub bytes: usize,
}

pub struct AtlasFile {
    pub grid: u32,
    pub res: [u32; 2],
    pub mips: u32,
    pub regions: Vec<AtlasRegion>,
}

pub fn parse_atlas(b: &[u8]) -> Result<AtlasFile, String> {
    if b.len() < 32 || &b[..4] != b"SIAT" || u32_at(b, 4) != 1 {
        return Err("not a version 1 SIAT atlas".into());
    }
    let n = u32_at(b, 24) as usize;
    let regions: Vec<AtlasRegion> = (0..n)
        .map(|i| {
            let o = 32 + i * 32;
            AtlasRegion {
                image: u32_at(b, o),
                level: u32_at(b, o + 4),
                size: [u32_at(b, o + 8), u32_at(b, o + 12)],
                offset: u64::from_le_bytes(b[o + 16..o + 24].try_into().unwrap()) as usize,
                bytes: u64::from_le_bytes(b[o + 24..o + 32].try_into().unwrap()) as usize,
            }
        })
        .collect();
    if regions.iter().any(|r| r.offset + r.bytes > b.len()) {
        return Err("atlas file is truncated".into());
    }
    Ok(AtlasFile { grid: u32_at(b, 8), res: [u32_at(b, 12), u32_at(b, 16)], mips: u32_at(b, 20), regions })
}

// ------------------------------------------------------------------------------------ terrain

/// The forest scene's ground: a graded square grid (3 m cells in the middle, up to 200 m at the
/// edge, +-60 km), the same under every scene. Heights include the Earth's curvature.
pub struct Terrain {
    pub n: usize,
    pub half: f32,
    pub near_half: f32,
    /// the grid's coordinates, the same along x and z
    pub xs: Vec<f32>,
    /// height of the bed at vertex (i, j): `heights[j * n + i]` (j along z)
    pub heights: Vec<f32>,
    /// water over the bed (m)
    pub depth: Vec<f32>,
    /// nearness of water, 0..255
    pub bank: Vec<u8>,
}

impl Terrain {
    pub fn parse(b: &[u8]) -> Result<Self, String> {
        if b.len() < 32 || &b[..4] != b"SITR" || u32_at(b, 4) != 1 {
            return Err("terrain.bin: not a version 1 SITR file".into());
        }
        let n = u32_at(b, 8) as usize;
        let need = 32 + n * 4 + n * n * 9;
        if b.len() < need {
            return Err("terrain.bin is truncated".into());
        }
        let floats = |o: usize, k: usize| -> Vec<f32> { b[o..o + k * 4].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
        let o = 32;
        Ok(Terrain {
            n,
            half: f32_at(b, 12),
            near_half: f32_at(b, 16),
            xs: floats(o, n),
            heights: floats(o + n * 4, n * n),
            depth: floats(o + n * 4 + n * n * 4, n * n),
            bank: b[o + n * 4 + n * n * 8..o + n * 4 + n * n * 9].to_vec(),
        })
    }

    fn interp(&self, values: &[f32], x: f32, z: f32) -> f32 {
        let n = self.n;
        let find = |v: f32| -> (usize, f32) {
            let k = self.xs.partition_point(|&c| c <= v).clamp(1, n - 1) - 1;
            (k, ((v - self.xs[k]) / (self.xs[k + 1] - self.xs[k])).clamp(0.0, 1.0))
        };
        let ((i, u), (j, v)) = (find(x), find(z));
        let h = |a: usize, b: usize| values[b * n + a];
        // the mesh's triangles: each cell split along the diagonal u + v = 1 (world.rs interp)
        if u + v <= 1.0 {
            h(i, j) + (h(i + 1, j) - h(i, j)) * u + (h(i, j + 1) - h(i, j)) * v
        } else {
            h(i + 1, j + 1) + (h(i, j + 1) - h(i + 1, j + 1)) * (1.0 - u) + (h(i + 1, j) - h(i + 1, j + 1)) * (1.0 - v)
        }
    }

    /// Height of the ground (the bed, under water) at (x, z), on the mesh's own triangles.
    pub fn height_at(&self, x: f32, z: f32) -> f32 {
        let height = self.interp(&self.heights, x, z);
        if height.is_finite() { height } else { 0.0 }
    }

    /// Height of the ground or, over water, of the water's surface.
    pub fn surface_at(&self, x: f32, z: f32) -> f32 {
        self.height_at(x, z) + self.interp(&self.depth, x, z)
    }
}

// -------------------------------------------------------------------------------------- scene

/// A plant that stands upright: its matrix is translate(pos) * rotate_y(yaw) * scale.
/// `data`: variant in bits 0..8, tint seed in 8..21 (never 0), dryness in 21..25, foliage look
/// in 28..32 (the desktop's PlantRec.data).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct Upright {
    pub pos: [f32; 3],
    pub scale: f32,
    pub yaw: f32,
    pub data: u32,
}

/// A plant that lies on the slope (grass patches, rocks, logs): its matrix is
/// translate(pos) * arc(+y -> up) * rotate_y(yaw) * scale, up = (up_x, sqrt(1 - up_x^2 - up_z^2), up_z).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct Tilted {
    pub pos: [f32; 3],
    pub scale: f32,
    pub yaw: f32,
    pub up_x: f32,
    pub up_z: f32,
    pub data: u32,
}

pub fn variant_of(data: u32) -> usize {
    (data & 0xFF) as usize
}
pub fn seed_of(data: u32) -> u32 {
    (data >> 8) & 0x1FFF
}

/// A benchmark forest: the desktop engine's own, grown to one radius.
pub struct Scene {
    bytes: Vec<u8>,
    /// plants of kind tree (they come first among the upright ones)
    pub trees: usize,
    upright: usize,
    tilted: usize,
    /// radius of the grown forest (m)
    pub forest_radius: f32,
    pub far_res: usize,
    widths: Option<Vec<f32>>,
}

const SCENE_HEADER: usize = 48;

impl Scene {
    pub fn parse(bytes: Vec<u8>) -> Result<Self, String> {
        let b = &bytes;
        if b.len() < SCENE_HEADER || &b[..4] != b"SISC" || !matches!(u32_at(b, 4), 1 | 2) {
            return Err("scene: unsupported SISC file".into());
        }
        let has_widths = u32_at(b, 4) == 2;
        let (trees, upright, tilted) = (u32_at(b, 8) as usize, u32_at(b, 12) as usize, u32_at(b, 16) as usize);
        let forest_radius = f32_at(b, 20);
        if u32_at(b, 24) != 24 || u32_at(b, 28) != 32 {
            return Err("scene: unexpected record sizes".into());
        }
        let far_res = u32_at(b, 32) as usize;
        let width_offset = SCENE_HEADER + upright * 24 + tilted * 32 + far_res * far_res * 4;
        if trees > upright || b.len() < width_offset + if has_widths { (upright + tilted) * 4 } else { 0 } {
            return Err("scene file is truncated or has invalid counts".into());
        }
        let widths = has_widths.then(|| {
            b[width_offset..width_offset + (upright + tilted) * 4]
                .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>()
        });
        if widths.as_ref().is_some_and(|sizes| sizes.iter().any(|&s| !s.is_finite() || s <= 0.0)) {
            return Err("scene: invalid horizontal scale".into());
        }
        if (b.as_ptr() as usize) % 4 != 0 {
            return Err("scene bytes are not 4-byte aligned".into());
        }
        Ok(Scene { bytes, trees, upright, tilted, forest_radius, far_res, widths })
    }

    /// PGMaps stores an independent horizontal scale after the common pack's mask.
    pub fn has_widths(&self) -> bool { self.widths.is_some() }

    pub fn width_scale(&self, index: usize, height_scale: f32) -> f32 {
        self.widths.as_ref().map_or(height_scale, |values| values[index])
    }

    /// Every upright plant: the trees first (`..self.trees`), then shrubs and other small ones.
    pub fn upright(&self) -> &[Upright] {
        bytemuck::cast_slice(&self.bytes[SCENE_HEADER..SCENE_HEADER + self.upright * 24])
    }

    /// The plants that lie on the slope.
    pub fn tilted(&self) -> &[Tilted] {
        let o = SCENE_HEADER + self.upright * 24;
        bytemuck::cast_slice(&self.bytes[o..o + self.tilted * 32])
    }

    /// All plants.
    pub fn plant_count(&self) -> usize {
        self.upright + self.tilted
    }

    /// The far ground mask, `far_res`^2 RGBA8 over the whole terrain (world.rs far_mask): R canopy
    /// cover inside the grown forest, G moisture, B dryness, A forest site density beyond it.
    pub fn far_mask(&self) -> &[u8] {
        let o = SCENE_HEADER + self.upright * 24 + self.tilted * 32;
        &self.bytes[o..o + self.far_res * self.far_res * 4]
    }
}
