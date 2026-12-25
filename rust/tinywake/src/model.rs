//! The network's weights, and a compact form of them for microcontrollers.

use alloc::vec::Vec;

use crate::{DIM, NET};

/// Channels inside the network, and loudness bands that go into it.
pub(crate) const WIDTH: usize = 15;
pub(crate) const BANDS: usize = 12;

/// 8-bit weights with one scale per output channel.
pub(crate) struct Layer {
    pub inputs: usize,
    pub scale: Vec<f32>,
    pub bytes: Vec<i8>,
    /// Row by row, with the scale applied.
    w: Vec<f32>,
}

impl Layer {
    pub fn new(scale: Vec<f32>, bytes: Vec<i8>) -> Self {
        let inputs = bytes.len() / scale.len();
        let w = bytes.iter().enumerate().map(|(i, &b)| f32::from(b) * scale[i / inputs]).collect();
        Self { inputs, scale, bytes, w }
    }

    pub fn rows(&self) -> core::slice::ChunksExact<'_, f32> {
        self.w.chunks_exact(self.inputs)
    }
}

/// Every channel filtered over time on its own, then the channels mixed.
pub(crate) struct Block {
    pub time: Layer,
    pub mix: Layer,
    pub bias: Vec<f32>,
}

pub struct Model {
    pub(crate) input: Layer,
    pub(crate) input_bias: Vec<f32>,
    /// a, b, c and the output.
    pub(crate) blocks: [Block; 4],
    pub(crate) mean: Vec<f32>,
    pub(crate) std: Vec<f32>,
}

/// Steps in time each block looks at.
const KERNELS: [usize; 4] = [5, 3, 5, 3];

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn bytes(&mut self, n: usize) -> Vec<i8> {
        let (now, rest) = self.0.split_at(n);
        self.0 = rest;
        now.iter().map(|&b| b as i8).collect()
    }

    fn floats(&mut self, n: usize) -> Vec<f32> {
        let (now, rest) = self.0.split_at(4 * n);
        self.0 = rest;
        now.as_chunks().0.iter().map(|&b| f32::from_le_bytes(b)).collect()
    }

    fn layer(&mut self, outputs: usize, inputs: usize) -> Layer {
        Layer::new(self.floats(outputs), self.bytes(outputs * inputs))
    }
}

impl Model {
    /// Reads what `to_bytes` wrote. Panics on anything else.
    pub fn from_bytes(raw: &[u8]) -> Self {
        let mut r = Reader(raw);
        let model = Self {
            input: r.layer(WIDTH, 2 * BANDS),
            input_bias: r.floats(WIDTH),
            blocks: core::array::from_fn(|i| {
                let outputs = if i == 3 { NET } else { WIDTH };
                Block { time: r.layer(WIDTH, KERNELS[i]), mix: r.layer(outputs, WIDTH), bias: r.floats(outputs) }
            }),
            mean: r.floats(DIM),
            std: r.floats(DIM),
        };
        assert!(r.0.is_empty(), "the model has another shape");
        model
    }

    /// About 2,800 bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let floats = |out: &mut Vec<u8>, x: &[f32]| out.extend(x.iter().flat_map(|x| x.to_le_bytes()));
        let layer = |out: &mut Vec<u8>, l: &Layer| {
            floats(out, &l.scale);
            out.extend(l.bytes.iter().map(|&b| b as u8));
        };
        layer(&mut out, &self.input);
        floats(&mut out, &self.input_bias);
        for b in &self.blocks {
            layer(&mut out, &b.time);
            layer(&mut out, &b.mix);
            floats(&mut out, &b.bias);
        }
        floats(&mut out, &self.mean);
        floats(&mut out, &self.std);
        out
    }
}
