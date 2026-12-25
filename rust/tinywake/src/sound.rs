//! Sound to vectors, a little at a time: nothing is worked out twice.

use alloc::collections::VecDeque;
use alloc::vec::Vec;
use core::array::from_fn;
use core::f32::consts::PI;

use crate::fft::Fft;
use crate::model::{BANDS, Block, Model, WIDTH};
use crate::{CEP, DIM, FFT, HOP, NET, RATE, STEP, Vector, dot, unit};

const MFCC: f32 = 0.2; // share of plain cepstra in the comparison
const MELS: usize = 32;
const COEFS: usize = CEP / 2;
/// The window has 400 samples, with silence on both sides to make 512.
const WINDOW: usize = 400;
const SIDE: usize = (FFT - WINDOW) / 2;
/// Cepstra are taken from frames 12 to 5 before the end of the view.
const BACK: usize = 12;

struct Tables {
    fft: Fft,
    window: Vec<f32>,
    /// First FFT bin of every mel band, and its weights from there on.
    filters: [(usize, Vec<f32>); MELS],
    /// Weight of every mel band in each of the 12 bands.
    bands: [[f32; MELS]; BANDS],
    dct: [[f32; MELS]; COEFS],
}

impl Tables {
    fn new() -> Self {
        // 32 bands from 60 to 3800 Hz on the Slaney mel scale, each with equal area
        let k = 27.0 / libm::log(6.4);
        let (low, high) = (60.0 * 3.0 / 200.0, 15.0 + libm::log(3.8) * k);
        let edge = |i: usize| {
            let m = low + (high - low) * i as f64 / (MELS + 1) as f64;
            if m >= 15.0 { 1000.0 * libm::exp((m - 15.0) / k) } else { m * 200.0 / 3.0 }
        };
        let filter = |i: usize| {
            let (a, b, c) = (edge(i), edge(i + 1), edge(i + 2));
            let weight = |j: usize| {
                let f = (j * RATE) as f64 / FFT as f64;
                (((f - a) / (b - a)).min((c - f) / (c - b)).max(0.0) * 2.0 / (c - a)) as f32
            };
            let bins = FFT / 2;
            let first = (0..bins).find(|&j| weight(j) > 0.0).unwrap_or(0);
            (first, (first..bins).map(weight).take_while(|&w| w > 0.0).collect())
        };
        let hann = |i: usize| (0.5 - 0.5 * libm::cosf(2.0 * PI * i as f32 / WINDOW as f32)) * 32767.0;
        let wide = (MELS - 1) as f32 / (BANDS - 1) as f32;
        Self {
            fft: Fft::new(),
            window: (0..WINDOW).map(hann).collect(),
            filters: from_fn(filter),
            bands: from_fn(|b| from_fn(|m| (1.0 - (m as f32 - b as f32 * wide).abs() / wide).max(0.0))),
            dct: from_fn(|c| from_fn(|m| libm::cosf(PI * (m as f32 + 0.5) * (c + 1) as f32 / MELS as f32) / 4.0)),
        }
    }

    /// Power in every mel band of 512 samples.
    fn mel(&self, sound: &[f32]) -> [f32; MELS] {
        let mut x = [0.0; FFT];
        for ((x, s), w) in x[SIDE..].iter_mut().zip(&sound[SIDE..]).zip(&self.window) {
            *x = s * w;
        }
        let power = self.fft.power(&x);
        from_fn(|i| {
            let (first, w) = &self.filters[i];
            dot(&power[*first..], w).max(1e-10)
        })
    }
}

type Channels = [f32; WIDTH];

/// One block of the network with the inputs it still needs.
struct Stage {
    past: VecDeque<Channels>,
    stride: usize,
}

impl Stage {
    fn new(stride: usize) -> Self {
        Self { past: VecDeque::new(), stride }
    }

    /// Gives a value once enough inputs have come.
    fn push<const N: usize>(&mut self, b: &Block, x: Channels, last: bool) -> Option<[f32; N]> {
        self.past.push_back(x);
        let kernel = b.time.inputs;
        if self.past.len() < kernel {
            return None;
        }
        let mut filtered = [0.0; WIDTH];
        for ((c, f), w) in filtered.iter_mut().enumerate().zip(b.time.rows()) {
            *f = w.iter().zip(&self.past).map(|(w, x)| w * x[c]).sum();
        }
        let mut out = [0.0; N];
        for (((i, o), w), bias) in out.iter_mut().enumerate().zip(b.mix.rows()).zip(&b.bias) {
            *o = dot(w, &filtered) + bias;
            if !last {
                *o = o.max(0.0);
                if self.stride == 1 {
                    *o += self.past[kernel / 2][i];
                }
            }
        }
        self.past.drain(..self.stride);
        Some(out)
    }
}

/// Feed it audio in -1..1 at 16 kHz, in chunks of any size.
pub struct Ears {
    model: &'static Model,
    tables: Tables,
    audio: Vec<f32>,
    /// Mel power of the first frame of a pair.
    half: Option<[f32; MELS]>,
    step: Option<[f32; BANDS]>,
    stages: [Stage; 4],
    cepstra: VecDeque<[f32; COEFS]>,
}

impl Ears {
    pub fn new(model: &'static Model) -> Self {
        Self {
            model,
            tables: Tables::new(),
            audio: Vec::new(),
            half: None,
            step: None,
            stages: [1, 2, 1, 1].map(Stage::new),
            cepstra: VecDeque::new(),
        }
    }

    /// One vector for every 40 ms, once the first 0.4 s are there.
    pub fn hear(&mut self, chunk: &[f32]) -> Vec<Vector> {
        self.audio.extend_from_slice(chunk);
        let mut out = Vec::new();
        let mut at = 0;
        while self.audio.len() >= at + FFT {
            let power = self.tables.mel(&self.audio[at..at + FFT]);
            at += STEP;
            out.extend(self.frame(power));
        }
        self.audio.drain(..at);
        out
    }

    fn frame(&mut self, power: [f32; MELS]) -> Option<Vector> {
        let (m, t) = (self.model, &self.tables);
        let log = power.map(|p| libm::log10f(p) + 2.0);
        self.cepstra.push_back(from_fn(|c| dot(&log, &t.dct[c])));
        if self.cepstra.len() > BACK {
            self.cepstra.pop_front();
        }
        let Some(first) = self.half.take() else {
            self.half = Some(power);
            return None;
        };
        let mean: [f32; MELS] = from_fn(|i| (first[i] + power[i]) / 2.0);
        let now = from_fn(|b| libm::log10f(dot(&mean, &t.bands[b]).max(1e-10)) + 2.0);
        let before = self.step.replace(now)?;
        let mut x: Channels = [0.0; WIDTH];
        for ((x, w), bias) in x.iter_mut().zip(m.input.rows()).zip(&m.input_bias) {
            *x = (dot(&w[..BANDS], &before) + dot(&w[BANDS..], &now) + bias).max(0.0);
        }
        let [a, b, c, last] = &mut self.stages;
        let x = a.push(&m.blocks[0], x, false)?;
        let x = b.push(&m.blocks[1], x, false)?;
        let x = c.push(&m.blocks[2], x, false)?;
        let net: [f32; NET] = last.push(&m.blocks[3], x, true)?;

        let mut out = [0.0; DIM];
        out[..NET].copy_from_slice(&net);
        for (i, o) in out[NET..].iter_mut().enumerate() {
            let from = i / COEFS * HOP;
            *o = (from..from + HOP).map(|f| self.cepstra[f][i % COEFS]).sum::<f32>() / HOP as f32;
        }
        for ((o, mean), std) in out.iter_mut().zip(&m.mean).zip(&m.std) {
            *o = (*o - mean) / std;
        }
        let (a, b) = out.split_at_mut(NET);
        for (part, share) in [(a, 1.0 - MFCC), (b, MFCC)] {
            unit(part);
            part.iter_mut().for_each(|v| *v *= libm::sqrtf(share));
        }
        Some(out)
    }
}
