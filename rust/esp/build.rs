//! Learns the phrase on the computer and puts it, with the network, into the firmware.
//!
//! TAKES: the zip from the phone app, a folder, or one wav file (16 kHz, one channel)
//! SENSITIVITY: 0.02 fires more often, -0.02 less

use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::{env, fs};

fn wav(raw: &[u8], name: &str) -> Vec<f32> {
    let mut r = hound::WavReader::new(Cursor::new(raw)).unwrap_or_else(|e| panic!("{name}: {e}"));
    let s = r.spec();
    let right = s.sample_rate == 16_000 && s.channels == 1 && s.bits_per_sample == 16;
    assert!(right, "{name} must have 16 kHz, one channel and 16 bits, but has {s:?}");
    r.samples::<i16>().map(|x| f32::from(x.expect("whole file")) / 32768.0).collect()
}

fn takes(path: &Path) -> Vec<Vec<f32>> {
    let read = |p: &Path| fs::read(p).unwrap_or_else(|e| panic!("can't read {}: {e}", p.display()));
    let is_wav = |p: &Path| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("wav"));
    if path.is_dir() {
        let mut files: Vec<PathBuf> = fs::read_dir(path).unwrap().map(|e| e.unwrap().path()).collect();
        files.sort();
        return files.iter().filter(|p| is_wav(p)).map(|p| wav(&read(p), &p.display().to_string())).collect();
    }
    if is_wav(path) {
        return vec![wav(&read(path), &path.display().to_string())];
    }
    let mut zip = zip::ZipArchive::new(Cursor::new(read(path))).expect("TAKES should be a zip, a folder or a wav");
    let mut out = Vec::new();
    for i in 0..zip.len() {
        let mut f = zip.by_index(i).unwrap();
        let name = f.name().unwrap().to_string();
        // The app's zip also has clips of mistakes; those must not be learned.
        if name.starts_with("takes/") && name.ends_with(".wav") {
            let mut raw = Vec::new();
            f.read_to_end(&mut raw).unwrap();
            out.push(wav(&raw, &name));
        }
    }
    out
}

fn main() {
    println!("cargo:rerun-if-env-changed=TAKES");
    println!("cargo:rerun-if-env-changed=SENSITIVITY");
    println!("cargo:rustc-link-arg-bins=-Tlinkall.x");
    let path = env::var("TAKES").expect("set TAKES to the zip from the phone app");
    println!("cargo:rerun-if-changed={path}");
    let takes = takes(Path::new(&path));
    let mut phrase = tinywake::enroll(&takes).unwrap_or_else(|e| panic!("can't learn from {path}: {e}"));
    if let Ok(s) = env::var("SENSITIVITY") {
        phrase.threshold += s.parse::<f32>().expect("SENSITIVITY should be a number");
    }
    println!("cargo:warning=learned {} takes of about {:.1} s", takes.len(), phrase.seconds);

    // One take with a little quiet around it, for the check at the start.
    let mut check = vec![0i16; 8000];
    check.extend(tinywake::trim(&takes[0]).iter().map(|x| (x * 32767.0) as i16));
    check.extend([0; 8000]);
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    fs::write(out.join("model.bin"), tinywake::MODEL.to_bytes()).unwrap();
    fs::write(out.join("phrase.bin"), phrase.to_bytes()).unwrap();
    fs::write(out.join("check.bin"), check.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
}
