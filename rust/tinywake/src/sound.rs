//! Sound to log-mel, and log-mel to vectors.

use std::f32::consts::PI;
use std::sync::{Arc, LazyLock};

use realfft::{RealFftPlanner, RealToComplex};

use crate::weights::{Block, Layer, MODEL};
use crate::{CEP, DIM, FFT, Frame, HOP, MELS, NET, RATE, SEE, STEP, Vector, dot, unit};

const MFCC: f32 = 0.2; // share of plain cepstra in the comparison
const BINS: usize = FFT / 2 + 1;
const BANDS: usize = 12;
const COEFS: usize = CEP / 2;

struct Tables {
    fft: Arc<dyn RealToComplex<f32>>,
    window: [f32; FFT],
    /// First FFT bin of every mel band, and its weights from there on.
    filters: Vec<(usize, Vec<f32>)>,
    /// Weight of every mel band in each of the 12 bands.
    bands: [[f32; MELS]; BANDS],
    dct: [[f32; MELS]; COEFS],
}

static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    // 32 bands from 60 to 3800 Hz on the Slaney mel scale, each with equal area
    let k = 27.0 / 6.4f64.ln();
    let (low, high) = (60.0 * 3.0 / 200.0, 15.0 + 3.8f64.ln() * k);
    let edge = |i: usize| {
        let m = low + (high - low) * i as f64 / (MELS + 1) as f64;
        if m >= 15.0 { 1000.0 * ((m - 15.0) / k).exp() } else { m * 200.0 / 3.0 }
    };
    let filters = (0..MELS)
        .map(|i| {
            let (a, b, c) = (edge(i), edge(i + 1), edge(i + 2));
            let weight = |j: usize| {
                let f = (j * RATE) as f64 / FFT as f64;
                (((f - a) / (b - a)).min((c - f) / (c - b)).max(0.0) * 2.0 / (c - a)) as f32
            };
            let first = (0..BINS).find(|&j| weight(j) > 0.0).unwrap_or(0);
            (first, (first..BINS).map(weight).take_while(|&w| w > 0.0).collect())
        })
        .collect();
    let mut window = [0.0; FFT];
    for i in 0..400 {
        window[56 + i] = (0.5 - 0.5 * (2.0 * PI * i as f32 / 400.0).cos()) * 32767.0;
    }
    let wide = (MELS - 1) as f32 / (BANDS - 1) as f32;
    Tables {
        fft: RealFftPlanner::new().plan_fft_forward(FFT),
        window,
        filters,
        bands: std::array::from_fn(|b| {
            std::array::from_fn(|m| (1.0 - (m as f32 - b as f32 * wide).abs() / wide).max(0.0))
        }),
        dct: std::array::from_fn(|c| {
            std::array::from_fn(|m| (PI * (m as f32 + 0.5) * (c + 1) as f32 / MELS as f32).cos() / 4.0)
        }),
    }
});

/// Audio in -1..1 at 16 kHz to one frame every 10 ms.
pub fn mel(audio: &[f32]) -> Vec<Frame> {
    let t = &*TABLES;
    let mut spectrum = t.fft.make_output_vec();
    let mut scratch = t.fft.make_scratch_vec();
    let mut buffer = [0.0; FFT];
    let mut power = [0.0; BINS];
    (audio.windows(FFT).step_by(STEP))
        .map(|sound| {
            for ((b, s), w) in buffer.iter_mut().zip(sound).zip(&t.window) {
                *b = s * w;
            }
            t.fft.process_with_scratch(&mut buffer, &mut spectrum, &mut scratch).expect("sizes match");
            for (p, s) in power.iter_mut().zip(&spectrum) {
                *p = s.norm_sqr();
            }
            std::array::from_fn(|i| {
                let (first, w) = &t.filters[i];
                dot(&power[*first..], w).max(1e-10).log10() + 2.0
            })
        })
        .collect()
}

fn dense(layer: &Layer, bias: &[f32], x: &[f32]) -> Vec<f32> {
    layer.w.iter().zip(bias).map(|(w, b)| dot(w, x) + b).collect()
}

fn relu(mut x: Vec<f32>) -> Vec<f32> {
    x.iter_mut().for_each(|v| *v = v.max(0.0));
    x
}

/// Every channel filtered over time on its own, then the channels mixed.
fn block(b: &Block, x: &[Vec<f32>], stride: usize) -> Vec<Vec<f32>> {
    (x.windows(b.time.w[0].len()).step_by(stride))
        .map(|view| {
            let filtered: Vec<f32> =
                (b.time.w.iter().enumerate()).map(|(c, w)| w.iter().zip(view).map(|(w, x)| w * x[c]).sum()).collect();
            dense(&b.mix, &b.bias, &filtered)
        })
        .collect()
}

fn hidden(b: &Block, x: &[Vec<f32>], stride: usize) -> Vec<Vec<f32>> {
    let mut y: Vec<_> = block(b, x, stride).into_iter().map(relu).collect();
    if stride == 1 {
        for (y, x) in y.iter_mut().zip(&x[b.time.w[0].len() / 2..]) {
            y.iter_mut().zip(x).for_each(|(y, x)| *y += x);
        }
    }
    y
}

fn network(x: &[Frame]) -> Vec<Vec<f32>> {
    let (t, m) = (&*TABLES, &*MODEL);
    let steps: Vec<[f32; BANDS]> = (x.as_chunks::<2>().0.iter())
        .map(|[a, b]| {
            let power: Frame = std::array::from_fn(|i| (10f32.powf(a[i] - 2.0) + 10f32.powf(b[i] - 2.0)) / 2.0);
            std::array::from_fn(|i| dot(&power, &t.bands[i]).max(1e-10).log10() + 2.0)
        })
        .collect();
    let x: Vec<_> = steps.windows(2).map(|p| relu(dense(&m.input, &m.input_bias, p.as_flattened()))).collect();
    block(&m.out, &hidden(&m.c, &hidden(&m.b, &hidden(&m.a, &x, 1), 2), 1), 1)
}

/// Log-mel to unit vectors, one for every `HOP` frames once `SEE` are there.
pub fn embed(x: &[Frame]) -> Vec<Vector> {
    if x.len() < SEE {
        return Vec::new();
    }
    let (t, m) = (&*TABLES, &*MODEL);
    let steps = (x.len() - SEE) / HOP + 1;
    let net = network(&x[..(steps - 1) * HOP + SEE]);
    assert_eq!(net.len(), steps);
    let scale = |i: usize, v: f32| (v - m.mean[i]) / m.std[i];
    (net.iter().enumerate())
        .map(|(s, net)| {
            let mut out = [0.0; DIM];
            for i in 0..NET {
                out[i] = scale(i, net[i]);
            }
            // Cepstra of two short stretches near the end of the view.
            for half in 0..2 {
                let from = s * HOP + SEE - 12 + 4 * half;
                for (c, dct) in t.dct.iter().enumerate() {
                    let i = NET + half * COEFS + c;
                    out[i] = scale(i, x[from..from + 4].iter().map(|f| dot(f, dct)).sum::<f32>() / 4.0);
                }
            }
            let (a, b) = out.split_at_mut(NET);
            for (part, share) in [(a, 1.0 - MFCC), (b, MFCC)] {
                unit(part);
                part.iter_mut().for_each(|v| *v *= share.sqrt());
            }
            out
        })
        .collect()
}
