//! What the `near` technique loads beyond the harness's pack: the reduced meshes
//! (`near_NN.bin`, written by web/tools/near_lods.py) and the mesh materials (`tex_<species>.bin`,
//! the pack's optional textures step). Also the page's URL parameters.
//!
//! The harness hands a technique only the pack's plants, atlases, terrain and scene, and builds it
//! in one synchronous call, so these files are fetched here, synchronously, by the technique
//! itself: no shared file of the harness had to change for it.

use glam::Vec3;
use wasm_bindgen::{JsCast, JsValue};

/// A parameter of the page's URL (`?name=value`), if it is there.
pub fn url_param(name: &str) -> Option<String> {
    let location = js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("location")).ok()?;
    let search = js_sys::Reflect::get(&location, &JsValue::from_str("search")).ok()?.as_string()?;
    search.trim_start_matches('?').split('&').find_map(|kv| {
        let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
        (k == name).then(|| v.to_string())
    })
}

/// Fetch a file of the server's and wait for it. (A synchronous request on the page's own thread
/// cannot ask for bytes; it asks for text in a character set that maps every byte to one
/// character, and takes the bytes back out of the characters.)
pub fn fetch_sync(url: &str) -> Result<Vec<u8>, String> {
    // A page that has already fetched the file (the demo, and any page on the site's compressed
    // pack, whose parts it decodes before the technique starts) leaves it in `globalThis.siFiles`,
    // a Map from this URL to its bytes: take it from there, once.
    if let Some(map) = js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("siFiles")).ok().and_then(|m| m.dyn_into::<js_sys::Map>().ok()) {
        let key = JsValue::from_str(url);
        if let Ok(a) = map.get(&key).dyn_into::<js_sys::Uint8Array>() {
            if !url.starts_with("packs/pgmaps/") { map.delete(&key); }
            return Ok(a.to_vec());
        }
    }
    if url.starts_with("packs/pgmaps/") { return Err(format!("Missing prepared mesh: {url}")); }
    let f = js_sys::Function::new_with_args(
        "url",
        "var x = new XMLHttpRequest(); x.open('GET', url, false); x.overrideMimeType('text/plain; charset=x-user-defined'); x.send();
         if (x.status !== 200) return x.status;
         var s = x.responseText, n = s.length, a = new Uint8Array(n);
         for (var i = 0; i < n; i++) a[i] = s.charCodeAt(i) & 255;
         return a;",
    );
    let r = f.call1(&JsValue::NULL, &JsValue::from_str(url)).map_err(|e| format!("{url}: {e:?}"))?;
    match r.dyn_into::<js_sys::Uint8Array>() {
        Ok(a) => Ok(a.to_vec()),
        Err(status) => Err(format!("{url}: HTTP {}", status.as_f64().unwrap_or(0.0))),
    }
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn f32_at(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

/// Bytes of a vertex of a near file: position, packed normal / flags / cover, uv.
pub const VERTEX_BYTES: usize = 24;

#[derive(Clone, Copy, Debug)]
pub struct MeshRec {
    pub first_level: u32,
    pub level_count: u32,
    pub centre: Vec3,
    pub radius: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct LevelRec {
    pub first_index: u32,
    pub index_count: u32,
    pub base_vertex: u32,
    /// the grid the level's vertices were merged on (m, in the mesh's own space; 0 = as modelled)
    pub cell: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct PartRec {
    pub mesh: u32,
    /// part -> plant, 3 x 4, row major
    pub m: [f32; 12],
    /// its largest axis scale
    pub scale: f32,
}

impl PartRec {
    pub fn apply(&self, p: Vec3) -> Vec3 {
        let m = &self.m;
        Vec3::new(m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3], m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7], m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11])
    }
}

/// One variant's reduced meshes (web/tools/near_lods.py has the format).
pub struct NearFile {
    pub meshes: Vec<MeshRec>,
    pub levels: Vec<LevelRec>,
    pub parts: Vec<PartRec>,
    /// mean of the species' translucency map (the desktop normalises it to 0.33)
    pub translucency: f32,
    /// foliage brightness scale (the desktop's 0.09 / the texture's mean luminance)
    pub brightness: f32,
    pub vertices: std::ops::Range<usize>,
    pub indices: std::ops::Range<usize>,
}

pub fn parse_near(b: &[u8]) -> Result<NearFile, String> {
    if b.len() < 40 || &b[..4] != b"SINR" || u32_at(b, 4) != 1 {
        return Err("not a version 1 SINR file (web/tools/near_lods.py)".into());
    }
    let (nm, np, nl, nv, ni) = (u32_at(b, 8) as usize, u32_at(b, 12) as usize, u32_at(b, 16) as usize, u32_at(b, 20) as usize, u32_at(b, 24) as usize);
    let (tb, scale) = (f32_at(b, 28), f32_at(b, 32));
    let mut o = 40;
    if b.len() < o + nm * 24 + nl * 16 + np * 56 + nv * VERTEX_BYTES + ni * 4 {
        return Err("near file is truncated".into());
    }
    let meshes = (0..nm)
        .map(|i| {
            let p = o + i * 24;
            MeshRec { first_level: u32_at(b, p), level_count: u32_at(b, p + 4), centre: Vec3::new(f32_at(b, p + 8), f32_at(b, p + 12), f32_at(b, p + 16)), radius: f32_at(b, p + 20) }
        })
        .collect();
    o += nm * 24;
    let levels = (0..nl)
        .map(|i| {
            let p = o + i * 16;
            LevelRec { first_index: u32_at(b, p), index_count: u32_at(b, p + 4), base_vertex: u32_at(b, p + 8), cell: f32_at(b, p + 12) }
        })
        .collect();
    o += nl * 16;
    let parts = (0..np)
        .map(|i| {
            let p = o + i * 56;
            let mut m = [0.0; 12];
            for (k, v) in m.iter_mut().enumerate() {
                *v = f32_at(b, p + 4 + k * 4);
            }
            PartRec { mesh: u32_at(b, p), m, scale: f32_at(b, p + 52) }
        })
        .collect();
    o += np * 56;
    Ok(NearFile {
        meshes,
        levels,
        parts,
        translucency: if tb > 0.0 { tb } else { 0.33 },
        brightness: scale,
        vertices: o..o + nv * VERTEX_BYTES,
        indices: o + nv * VERTEX_BYTES..o + nv * VERTEX_BYTES + ni * 4,
    })
}

/// One map of a species' texture file (the pack's `tex_<species>.bin`): BC7, levels largest first.
pub struct TexMap {
    /// 0 foliage colour + alpha, 1 foliage normal + translucency, 2 bark colour, 3 bark normal + occlusion + height
    pub slot: u32,
    pub width: u32,
    pub height: u32,
    pub levels: u32,
    pub srgb: bool,
    pub offset: usize,
    pub bytes: usize,
}

pub fn parse_textures(b: &[u8]) -> Result<Vec<TexMap>, String> {
    if b.len() < 16 || &b[..4] != b"SITX" || u32_at(b, 4) != 1 {
        return Err("not a version 1 SITX file".into());
    }
    let n = u32_at(b, 8) as usize;
    let maps: Vec<TexMap> = (0..n)
        .map(|i| {
            let o = 16 + i * 40;
            TexMap {
                slot: u32_at(b, o),
                width: u32_at(b, o + 4),
                height: u32_at(b, o + 8),
                levels: u32_at(b, o + 12),
                srgb: u32_at(b, o + 16) != 0,
                offset: u64::from_le_bytes(b[o + 24..o + 32].try_into().unwrap()) as usize,
                bytes: u64::from_le_bytes(b[o + 32..o + 40].try_into().unwrap()) as usize,
            }
        })
        .collect();
    if maps.iter().any(|m| m.offset + m.bytes > b.len()) {
        return Err("texture file is truncated".into());
    }
    Ok(maps)
}
