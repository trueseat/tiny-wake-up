use std::f32::consts::TAU;

use realfft::RealFftPlanner;

use crate::weights::{BANK, MARGIN};
use crate::{DIM, HOP, Phrase, QUIET, RATE, SEE, STEP, Vector, distances, dot, unit, vectors};

const LEAD: usize = 150; // frames of quiet put before a take
const MIN_FRAMES: usize = 30;
const AROUND: usize = 5; // frames kept on both sides of a trimmed take

/// Small repeatable random numbers (splitmix64).
struct Random(u64);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }

    fn uniform(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.next()
    }

    fn normal(&mut self) -> f32 {
        (-2.0 * (1.0 - self.next()).ln()).sqrt() * (TAU * self.next()).cos()
    }
}

fn rms(x: &[f32]) -> f32 {
    (dot(x, x) / x.len().max(1) as f32 + 1e-12).sqrt()
}

/// Keeps the phrase: from the first to the last stretch that stands out from the room's noise.
///
/// Clicks and faint sounds before or after are left out. Room noise left around a take would be learned
/// as part of the phrase, and then nearly any sound would wake it.
pub fn trim(audio: &[f32]) -> &[f32] {
    let square = |x: &f32| f64::from(*x).powi(2);
    let power: Vec<f64> = audio.chunks_exact(STEP).map(|c| c.iter().map(square).sum::<f64>() / STEP as f64).collect();
    let level: Vec<f64> = (0..power.len())
        .map(|i| (power[i.saturating_sub(2)..(i + 3).min(power.len())].iter().sum::<f64>() / 5.0).sqrt())
        .collect();
    let top = level.iter().copied().fold(0.0, f64::max);
    // A microphone may start with pure zeros; they say nothing about the room.
    let mut some: Vec<f64> = level.iter().zip(&power).filter(|(_, p)| **p > 1e-10).map(|(l, _)| *l).collect();
    some.sort_by(f64::total_cmp);
    let tenth = &some[..(some.len() / 10).max(1).min(some.len())];
    let mut noise = tenth.iter().sum::<f64>() / tenth.len().max(1) as f64;
    if some.iter().filter(|l| **l < noise * 2.0).count() < 40 {
        noise = 0.0; // less than 0.4 s of it: a tightly cut take, and this is quiet speech
    }
    let floor = (top * 10f64.powf(-1.5)).max((noise * 2.0).min(top / 4.0)).max(1e-5);

    let mut parts: Vec<(Vec<usize>, f64)> = Vec::new(); // steps of each stretch, its energy
    for i in (0..level.len()).filter(|&i| level[i] > floor) {
        match parts.last_mut() {
            Some((steps, sum)) if i - steps[steps.len() - 1] <= 30 => {
                steps.push(i);
                *sum += power[i];
            }
            _ => parts.push((vec![i], power[i])),
        }
    }
    let most = parts.iter().map(|p| p.1).fold(0.0, f64::max);
    parts.retain(|(steps, sum)| *sum == most || (steps.len() >= 10 && *sum > most / 10.0));
    match (parts.first(), parts.last()) {
        (Some((a, _)), Some((b, _))) => &audio[a[0] * STEP..(b[b.len() - 1] + 1) * STEP],
        _ => &[],
    }
}

/// The same take in an invented room with invented noise.
fn noisy(audio: &[f32], level: f32, snr: f32, r: &mut Random) -> Vec<f32> {
    let n = audio.len();
    let decay = r.uniform(0.15, 0.6);
    let mut room: Vec<f32> =
        (0..RATE / 2).map(|i| r.normal() * (-6.9 * i as f32 / RATE as f32 / decay).exp()).collect();
    let echo = r.uniform(0.1, 0.6) / dot(&room, &room).sqrt();
    room.iter_mut().for_each(|x| *x *= echo);
    room[0] = 1.0;

    let size = (n + room.len()).next_power_of_two();
    let mut plan = RealFftPlanner::<f32>::new();
    let (forward, back) = (plan.plan_fft_forward(size), plan.plan_fft_inverse(size));
    let spectrum = |x: &[f32]| {
        let mut x = x.to_vec();
        x.resize(size, 0.0);
        let mut out = forward.make_output_vec();
        forward.process(&mut x, &mut out).expect("sizes match");
        out
    };
    let sound = |mut s: Vec<realfft::num_complex::Complex<f32>>, level: f32| {
        // Rounding leaves tiny imaginary parts here, which the library refuses.
        s[0].im = 0.0;
        s[size / 2].im = 0.0;
        let mut out = back.make_output_vec();
        back.process(&mut s, &mut out).expect("sizes match");
        out.truncate(n);
        let gain = level / rms(&out);
        out.iter_mut().for_each(|x| *x *= gain);
        out
    };
    let mut wet = spectrum(audio);
    wet.iter_mut().zip(spectrum(&room)).for_each(|(a, b)| *a *= b);
    let wet = sound(wet, rms(audio));

    let white: Vec<f32> = (0..size).map(|_| r.normal()).collect();
    let slope = r.uniform(0.5, 1.5);
    let mut noise = spectrum(&white);
    for (i, x) in noise.iter_mut().enumerate() {
        *x *= ((i * RATE) as f32 / size as f32).max(50.0).powf(-slope);
    }
    let mut noise = sound(noise, 1.0);
    // Real noise comes and goes.
    let swell: Vec<f32> = (0..n / 1600 + 2).map(|_| (0.8 * r.normal()).exp()).collect();
    for (i, x) in noise.iter_mut().enumerate() {
        let (k, part) = (i / 1600, (i % 1600) as f32 / 1600.0);
        *x *= swell[k] * (1.0 - part) + swell[k + 1] * part;
    }
    let loud = level / rms(&noise) * 10f32.powf(-snr / 20.0);
    let sum: Vec<f32> = wet.iter().zip(&noise).map(|(a, b)| a + loud * b).collect();
    // Microphones differ in tone and loudness.
    let tilt = r.uniform(-0.4, 0.4);
    let gain = 10f32.powf(r.uniform(-40.0, -14.0) / 20.0) / level.max(1e-4);
    (0..n)
        .map(|i| {
            let x = sum[i] + if i > 0 { tilt * sum[i - 1] } else { 0.0 };
            (x * gain + 3e-4 * r.normal()).clamp(-1.0, 1.0)
        })
        .collect()
}

/// Pairs (step of r, step of q) on the cheapest warp of whole against whole, and its cost.
fn align(r: &[Vector], q: &[Vector]) -> (Vec<(usize, usize)>, f32) {
    const MOVES: [(usize, usize); 5] = [(1, 1), (1, 2), (2, 1), (1, 0), (0, 1)];
    let (rows, cols) = (r.len(), q.len());
    let cost = |i: usize, j: usize| 1.0 - dot(&r[i], &q[j]);
    let mut d = vec![vec![f32::INFINITY; cols]; rows];
    let mut came = vec![vec![(0, 0); cols]; rows];
    // The last two moves are for lengths that differ more than twofold.
    for moves in [&MOVES[..3], &MOVES[..]] {
        d.iter_mut().for_each(|row| row.fill(f32::INFINITY));
        d[0][0] = cost(0, 0);
        for i in 0..rows {
            for j in 0..cols {
                for &(a, b) in moves {
                    if i >= a && j >= b {
                        let skipped = if a == 2 { cost(i - 1, j) } else { 0.0 };
                        let v = d[i - a][j - b] + cost(i, j) + skipped;
                        if v < d[i][j] {
                            (d[i][j], came[i][j]) = (v, (a, b));
                        }
                    }
                }
            }
        }
        if d[rows - 1][cols - 1].is_finite() {
            break;
        }
    }
    let (mut i, mut j) = (rows - 1, cols - 1);
    let mut pairs = vec![(i, j)];
    while (i, j) != (0, 0) {
        let (a, b) = came[i][j];
        if a == 2 {
            pairs.push((i - 1, j));
        }
        (i, j) = (i - a, j - b);
        pairs.push((i, j));
    }
    (pairs, d[rows - 1][cols - 1] / rows as f32)
}

/// One mean template from, per take, the vectors of the take and of its noisy copies.
fn merge(groups: &[Vec<Vec<Vector>>]) -> Vec<Vector> {
    // The take that is closest to all the others gives the timing.
    let routes = |a: &Vec<Vec<Vector>>| groups.iter().map(|b| align(&a[0], &b[0])).collect::<Vec<_>>();
    let total = |r: &Vec<(_, f32)>| r.iter().map(|(_, cost)| cost).sum::<f32>();
    let (best, routes) = (groups.iter().map(routes).enumerate())
        .min_by(|(_, a), (_, b)| total(a).total_cmp(&total(b)))
        .expect("at least one take");
    let mut out = vec![[0.0; DIM]; groups[best][0].len()];
    for (g, (group, (pairs, _))) in groups.iter().zip(&routes).enumerate() {
        for version in group {
            let mut warped = vec![[0.0; DIM]; out.len()];
            if g == best {
                warped.clone_from(version);
            } else {
                for &(a, b) in pairs {
                    warped[a].iter_mut().zip(&version[b]).for_each(|(s, x)| *s += x);
                }
                warped.iter_mut().for_each(|v| unit(v));
            }
            for (o, w) in out.iter_mut().zip(&warped) {
                o.iter_mut().zip(w).for_each(|(o, w)| *o += w);
            }
        }
    }
    out.iter_mut().for_each(|v| unit(v));
    out
}

/// How near ordinary speech comes: mean of the 6 closest moments of the bank.
fn closest_speech(template: &[Vector]) -> f32 {
    let block = (QUIET * RATE as f64) as usize / STEP / HOP;
    let d = distances(template, &BANK);
    let mut low: Vec<f32> = d.chunks_exact(block).map(|c| c.iter().copied().fold(f32::INFINITY, f32::min)).collect();
    low.sort_by(f32::total_cmp);
    low[..6].iter().sum::<f32>() / 6.0
}

/// Takes are recordings at 16 kHz holding the phrase once each.
pub fn enroll<T: AsRef<[f32]>>(takes: &[T]) -> Result<Phrase, String> {
    if takes.is_empty() {
        return Err("no takes".into());
    }
    let mut r = Random(0);
    let mut groups = Vec::new();
    let mut seconds = 0.0;
    for take in takes {
        let sound = trim(take.as_ref());
        let frames = sound.len() / STEP;
        if frames < MIN_FRAMES {
            return Err(format!("take is too short: {:.2} s of sound", frames as f32 / 100.0));
        }
        seconds += frames as f32 / 100.0 / takes.len() as f32;
        let level = rms(sound);
        let n = frames + 2 * AROUND;
        let mut padded = vec![0.0; (LEAD + AROUND) * STEP];
        padded.extend_from_slice(sound);
        padded.resize(padded.len() + (50 + AROUND) * STEP, 0.0);
        let mut versions = vec![padded.iter().map(|x| x + 1e-4 * r.normal()).collect::<Vec<_>>()];
        versions.extend([20.0, 10.0].map(|snr| noisy(&padded, level, snr, &mut r)));
        let start = (LEAD + 13 - SEE).div_ceil(HOP);
        let end = (LEAD + n + 5 - SEE) / HOP + 1;
        groups.push(versions.iter().map(|v| vectors(v)[start..end].to_vec()).collect());
    }
    let template = merge(&groups);
    let threshold = closest_speech(&template) - *MARGIN;
    Ok(Phrase { template, threshold, seconds })
}
