//! A wake phrase from a few recorded takes, with no training.
//!
//! The same method as `src/tinywake/tiny.py`, which explains the choices:
//! sound -> log-mel -> tiny network -> one vector every 40 ms -> time warping against a template.

mod enroll;
mod listen;
mod sound;
mod weights;

pub use enroll::{Phrase, enroll, trim};
pub use listen::{Listener, distances};
pub use sound::{embed, mel};

pub const RATE: usize = 16_000;
/// Samples per frame, 10 ms.
pub const STEP: usize = 160;
const FFT: usize = 512;
/// The network sees 40 frames and gives a vector every 4.
pub const SEE: usize = 40;
pub const HOP: usize = 4;
const MELS: usize = 32;
/// Numbers from the network, and from plain cepstra.
const NET: usize = 20;
const CEP: usize = 26;
pub const DIM: usize = NET + CEP;
/// Seconds without a second trigger.
const QUIET: f64 = 1.5;

pub type Frame = [f32; MELS];
pub type Vector = [f32; DIM];

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn unit(v: &mut [f32]) {
    let n = dot(v, v).sqrt() + 1e-6;
    v.iter_mut().for_each(|x| *x /= n);
}
