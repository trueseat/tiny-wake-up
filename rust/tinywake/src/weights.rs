//! Reads the numpy files made by `experiments/final_export.py`.

use std::collections::HashMap;
use std::io::{Cursor, Read};
use std::sync::LazyLock;

use crate::{DIM, Vector, unit};

pub struct Layer {
    /// One row per output channel.
    pub w: Vec<Vec<f32>>,
}

pub struct Block {
    pub time: Layer,
    pub mix: Layer,
    pub bias: Vec<f32>,
}

pub struct Model {
    pub input: Layer,
    pub input_bias: Vec<f32>,
    pub a: Block,
    pub b: Block,
    pub c: Block,
    pub out: Block,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub margin: f32,
}

enum Array {
    Bytes(Vec<i8>),
    Floats(Vec<f32>),
}

fn read(file: &'static [u8]) -> HashMap<String, Array> {
    let mut zip = zip::ZipArchive::new(Cursor::new(file)).expect("built-in file is a zip");
    let mut out = HashMap::new();
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).expect("built-in file is whole");
        let name = entry.name().expect("plain name").trim_end_matches(".npy").to_owned();
        let mut raw = Vec::new();
        entry.read_to_end(&mut raw).expect("built-in file is whole");
        // npy, version 1: 8 bytes, the header's length in 2 bytes, the header, the numbers
        let start = 10 + u16::from_le_bytes([raw[8], raw[9]]) as usize;
        let header = String::from_utf8_lossy(&raw[10..start]);
        let data = &raw[start..];
        let array = if header.contains("|i1") {
            Array::Bytes(data.iter().map(|&b| b as i8).collect())
        } else {
            assert!(header.contains("<f4"), "unexpected type in {name}");
            Array::Floats(data.as_chunks().0.iter().map(|&b| f32::from_le_bytes(b)).collect())
        };
        out.insert(name, array);
    }
    out
}

pub static MODEL: LazyLock<Model> = LazyLock::new(|| {
    let z = read(include_bytes!("../../../src/tinywake/tiny.npz"));
    let floats = |k: &str| match &z[k] {
        Array::Floats(v) => v.clone(),
        Array::Bytes(_) => panic!("{k} should be floats"),
    };
    // Weights are 8-bit with one scale per output channel.
    let layer = |k: &str| {
        let Array::Bytes(v) = &z[k] else { panic!("{k} should be 8-bit") };
        let scale = floats(&format!("{k}_scale"));
        let rows = v.chunks(v.len() / scale.len());
        let w = rows.zip(&scale).map(|(r, s)| r.iter().map(|&x| f32::from(x) * s).collect()).collect();
        Layer { w }
    };
    let block = |k: &str| Block {
        time: layer(&format!("{k}_time")),
        mix: layer(&format!("{k}_mix")),
        bias: floats(&format!("{k}_bias")),
    };
    Model {
        input: layer("in"),
        input_bias: floats("in_bias"),
        a: block("a"),
        b: block("b"),
        c: block("c"),
        out: block("out"),
        mean: floats("mean"),
        std: floats("std"),
        margin: floats("margin")[0],
    }
});

/// Vectors of ordinary Polish and English speech, used only while enrolling.
pub static BANK: LazyLock<Vec<Vector>> = LazyLock::new(|| {
    let z = read(include_bytes!("../../../src/tinywake/bank.npz"));
    let Array::Bytes(v) = &z["vectors"] else { panic!("the bank should be 8-bit") };
    let rows = v.as_chunks::<DIM>().0.iter();
    rows.map(|r| {
        let mut row = r.map(f32::from);
        unit(&mut row);
        row
    })
    .collect()
});
