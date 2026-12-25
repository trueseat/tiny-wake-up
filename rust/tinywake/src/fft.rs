//! Fourier transform in whole numbers: small chips have no hardware for fractions.

use alloc::vec::Vec;
use core::array::from_fn;
use core::f32::consts::PI;

use crate::FFT;

pub struct Fft {
    /// Cosine and minus sine of every step of half a turn, times 2^31.
    turn: Vec<(i32, i32)>,
}

/// Half of a times b / 2^31.
fn half(a: i32, b: i32) -> i32 {
    ((i64::from(a) * i64::from(b)) >> 32) as i32
}

impl Fft {
    pub fn new() -> Self {
        let whole = |x: f32| (f64::from(x) * 2_147_483_647.0) as i32;
        let angle = |i: usize| -2.0 * PI * i as f32 / FFT as f32;
        Self { turn: (0..FFT / 2).map(|i| (whole(libm::cosf(angle(i))), whole(libm::sinf(angle(i))))).collect() }
    }

    /// Power at every frequency below the highest.
    pub fn power(&self, x: &[f32; FFT]) -> [f32; FFT / 2] {
        let peak = x.iter().fold(0.0f32, |p, x| p.max(x.abs()));
        if peak < 1e-9 {
            return [0.0; FFT / 2];
        }
        // As large as fits: every stage halves the numbers, so they never overflow.
        let scale = 536_870_912.0 / peak;
        let bits = FFT.trailing_zeros();
        let mut v: [(i32, i32); FFT] = from_fn(|i| ((x[i.reverse_bits() >> (usize::BITS - bits)] * scale) as i32, 0));
        let mut span = 1;
        while span < FFT {
            let stride = FFT / 2 / span;
            for group in v.chunks_exact_mut(2 * span) {
                let (low, high) = group.split_at_mut(span);
                for ((a, b), &(c, s)) in low.iter_mut().zip(high).zip(self.turn.iter().step_by(stride)) {
                    let t = (half(b.0, c) - half(b.1, s), half(b.0, s) + half(b.1, c));
                    let h = (a.0 >> 1, a.1 >> 1);
                    *a = (h.0 + t.0, h.1 + t.1);
                    *b = (h.0 - t.0, h.1 - t.1);
                }
            }
            span *= 2;
        }
        let back = FFT as f32 / scale;
        let square = |x: i32| (i64::from(x) * i64::from(x)) as u64;
        from_fn(|i| (square(v[i].0) + square(v[i].1)) as f32 * (back * back))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_as_the_definition() {
        for loud in [1e-3f32, 1.0, 3e4] {
            let mut seed = 1u32;
            let x: [f32; FFT] = from_fn(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed as f32 / u32::MAX as f32 - 0.5) * loud
            });
            let power = Fft::new().power(&x);
            let total: f64 = power.iter().map(|&p| f64::from(p)).sum();
            for (k, &p) in power.iter().enumerate() {
                let (mut re, mut im) = (0.0f64, 0.0f64);
                for (i, &x) in x.iter().enumerate() {
                    let a = -2.0 * std::f64::consts::PI * ((i * k) % FFT) as f64 / FFT as f64;
                    re += f64::from(x) * a.cos();
                    im += f64::from(x) * a.sin();
                }
                let error = (f64::from(p) - re * re - im * im).abs();
                assert!(error < 1e-6 * total, "{k}: {p} but {}", re * re + im * im);
            }
        }
        assert_eq!(Fft::new().power(&[0.0; FFT]), [0.0; FFT / 2]);
    }
}
