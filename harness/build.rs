//! The technique registry: every `src/techniques/*.rs` (but mod.rs) is a technique module with a
//! `pub const ENTRY: Entry`. Listing them here, at build time, means adding a technique is adding
//! a file: no shared file is edited, so parallel experiment branches do not conflict.

use std::fmt::Write;

fn main() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join("techniques");
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .expect("src/techniques")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "rs") && p.file_stem().is_some_and(|s| s != "mod"))
        .map(|p| p.file_stem().unwrap().to_string_lossy().into_owned())
        .collect();
    names.sort();
    let pgmaps = std::env::var_os("CARGO_FEATURE_PGMAPS").is_some();
    let mut out = String::new();
    for n in &names {
        let path = dir.join(format!("{n}.rs"));
        println!("cargo:rerun-if-changed={}", path.display());
        writeln!(out, "#[path = {:?}]\npub mod {n};", path.to_string_lossy().replace('\\', "/")).unwrap();
    }
    if pgmaps { names.retain(|name| name == "tz_forest"); }
    writeln!(out, "/// Every technique in `src/techniques`, by file name.").unwrap();
    writeln!(out, "pub fn all() -> Vec<&'static Entry> {{\n    vec![{}]\n}}", names.iter().map(|n| format!("&{n}::ENTRY")).collect::<Vec<_>>().join(", ")).unwrap();
    std::fs::write(std::path::Path::new(&std::env::var("OUT_DIR").unwrap()).join("registry.rs"), out).unwrap();
}
