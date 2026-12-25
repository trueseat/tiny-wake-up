//! Used by experiments/rust_check.py. Reads DIR/N.f32 (all takes of phrase N, each in 48,000
//! samples), writes DIR/N.out: threshold, then the template. Also DIR/speech.f32 to vectors.
use std::{env, fs, path::Path};

fn read(p: &Path) -> Vec<f32> {
    let raw = fs::read(p).unwrap();
    raw.as_chunks().0.iter().map(|&b| f32::from_le_bytes(b)).collect()
}

fn write(p: &Path, x: impl Iterator<Item = f32>) {
    fs::write(p, x.flat_map(f32::to_le_bytes).collect::<Vec<_>>()).unwrap();
}

fn main() {
    let dir = env::args().nth(1).expect("a directory");
    let dir = Path::new(&dir);
    let speech = tinywake::embed(&tinywake::mel(&read(&dir.join("speech.f32"))));
    write(&dir.join("speech.out"), speech.into_iter().flatten());
    for n in 0.. {
        let file = dir.join(format!("{n}.f32"));
        if !file.exists() {
            break;
        }
        let audio = read(&file);
        let takes: Vec<_> = audio.chunks(48_000).collect();
        let p = tinywake::enroll(&takes).unwrap();
        write(&dir.join(format!("{n}.out")), [p.threshold].into_iter().chain(p.template.into_iter().flatten()));
    }
}
