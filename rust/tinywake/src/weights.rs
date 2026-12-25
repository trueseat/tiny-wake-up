//! Reads the numpy files made by `experiments/final_export.py`.

use std::collections::HashMap;
use std::io::{Cursor, Read};
use std::sync::LazyLock;

use crate::model::{Block, Layer, Model};
use crate::{DIM, Vector, unit};

enum Array {
    Bytes(Vec<i8>),
    Floats(Vec<f32>),
}

struct File(HashMap<String, Array>);

impl File {
    fn open(file: &'static [u8]) -> Self {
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
        Self(out)
    }

    fn floats(&self, k: &str) -> Vec<f32> {
        match &self.0[k] {
            Array::Floats(v) => v.clone(),
            Array::Bytes(_) => panic!("{k} should be floats"),
        }
    }

    fn bytes(&self, k: &str) -> Vec<i8> {
        match &self.0[k] {
            Array::Bytes(v) => v.clone(),
            Array::Floats(_) => panic!("{k} should be 8-bit"),
        }
    }

    fn layer(&self, k: &str) -> Layer {
        Layer::new(self.floats(&format!("{k}_scale")), self.bytes(k))
    }
}

static TINY: LazyLock<File> = LazyLock::new(|| File::open(include_bytes!("../../../src/tinywake/tiny.npz")));

pub static MODEL: LazyLock<Model> = LazyLock::new(|| Model {
    input: TINY.layer("in"),
    input_bias: TINY.floats("in_bias"),
    blocks: ["a", "b", "c", "out"].map(|k| Block {
        time: TINY.layer(&format!("{k}_time")),
        mix: TINY.layer(&format!("{k}_mix")),
        bias: TINY.floats(&format!("{k}_bias")),
    }),
    mean: TINY.floats("mean"),
    std: TINY.floats("std"),
});

/// Taken off the distance of ordinary speech to give the threshold.
pub static MARGIN: LazyLock<f32> = LazyLock::new(|| TINY.floats("margin")[0]);

/// Vectors of ordinary Polish and English speech, used only while enrolling.
pub static BANK: LazyLock<Vec<Vector>> = LazyLock::new(|| {
    let v = File::open(include_bytes!("../../../src/tinywake/bank.npz")).bytes("vectors");
    let rows = v.as_chunks::<DIM>().0.iter();
    rows.map(|r| {
        let mut row = r.map(f32::from);
        unit(&mut row);
        row
    })
    .collect()
});
