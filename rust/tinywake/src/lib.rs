//! A wake phrase from a few recorded takes, with no training.
//!
//! The same method as `src/tinywake/tiny.py`, which explains the choices:
//! sound -> log-mel -> tiny network -> one vector every 40 ms -> time warping against a template.
//!
//! Without the `enroll` feature it needs only an allocator, so it runs on a microcontroller.
#![cfg_attr(not(feature = "enroll"), no_std)]

extern crate alloc;

#[cfg(feature = "enroll")]
mod enroll;
mod fft;
mod listen;
mod model;
mod sound;
#[cfg(feature = "enroll")]
mod weights;

#[cfg(feature = "enroll")]
pub use enroll::{enroll, trim};
pub use listen::{Listener, Phrase, distances};
pub use model::Model;
pub use sound::Ears;
#[cfg(feature = "enroll")]
pub use weights::MODEL;

pub const RATE: usize = 16_000;
/// Samples per frame, 10 ms.
pub const STEP: usize = 160;
const FFT: usize = 512;
/// The network sees 40 frames and gives a vector every 4.
pub const SEE: usize = 40;
pub const HOP: usize = 4;
/// Numbers from the network, and from plain cepstra.
const NET: usize = 20;
const CEP: usize = 26;
pub const DIM: usize = NET + CEP;
/// Seconds without a second trigger.
const QUIET: f64 = 1.5;

pub type Vector = [f32; DIM];

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn unit(v: &mut [f32]) {
    let n = libm::sqrtf(dot(v, v)) + 1e-6;
    v.iter_mut().for_each(|x| *x /= n);
}

/// All vectors of a whole recording.
#[cfg(feature = "enroll")]
pub fn vectors(audio: &[f32]) -> Vec<Vector> {
    Ears::new(&MODEL).hear(audio)
}
