use alloc::vec;
use alloc::vec::Vec;

use crate::{DIM, Ears, FFT, HOP, Model, QUIET, RATE, SEE, STEP, Vector, dot};

#[derive(Clone, Debug)]
pub struct Phrase {
    pub template: Vec<Vector>,
    /// Below this distance it fires. Add 0.02 to fire more often, take 0.02 off for less.
    pub threshold: f32,
    pub seconds: f32,
}

impl Phrase {
    pub fn to_bytes(&self) -> Vec<u8> {
        let numbers = [self.threshold, self.seconds].into_iter().chain(self.template.iter().flatten().copied());
        numbers.flat_map(f32::to_le_bytes).collect()
    }

    pub fn from_bytes(raw: &[u8]) -> Self {
        let x: Vec<f32> = raw.as_chunks().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
        Self { threshold: x[0], seconds: x[1], template: x[2..].as_chunks::<DIM>().0.to_vec() }
    }
}

/// Feeds on vectors; gives how far each moment is from being the end of the template.
/// The stream may run up to twice as fast or slow. 0 is identical, unrelated sound is near 1.
struct Warp {
    last: Vec<f32>,
    before: Vec<f32>,
}

impl Warp {
    fn new(steps: usize) -> Self {
        Self { last: vec![1e3; steps], before: vec![1e3; steps] }
    }

    fn step(&mut self, template: &[Vector], v: &Vector) -> f32 {
        let cost: Vec<f32> = template.iter().map(|t| 1.0 - dot(t, v)).collect();
        let mut now = cost.clone();
        for i in 1..now.len() {
            let mut best = self.last[i - 1].min(self.before[i - 1]) + cost[i];
            if i > 1 {
                best = best.min(self.last[i - 2] + cost[i - 1] + cost[i]);
            }
            now[i] = best;
        }
        self.before = core::mem::replace(&mut self.last, now);
        self.last[cost.len() - 1] / cost.len() as f32
    }
}

pub fn distances(template: &[Vector], stream: &[Vector]) -> Vec<f32> {
    let mut warp = Warp::new(template.len());
    stream.iter().map(|v| warp.step(template, v)).collect()
}

/// Feed it audio in chunks of any size.
pub struct Listener {
    pub phrase: Phrase,
    ears: Ears,
    steps: usize,
    warp: Warp,
    quiet_until: f64,
}

impl Listener {
    #[cfg(feature = "enroll")]
    pub fn new(phrase: Phrase) -> Self {
        Self::with(&crate::MODEL, phrase)
    }

    pub fn with(model: &'static Model, phrase: Phrase) -> Self {
        let warp = Warp::new(phrase.template.len());
        Self { phrase, ears: Ears::new(model), steps: 0, warp, quiet_until: 0.0 }
    }

    /// (time in seconds, distance to the phrase) for every step this chunk completes.
    pub fn distances(&mut self, chunk: &[f32]) -> Vec<(f64, f32)> {
        let vectors = self.ears.hear(chunk);
        (vectors.iter())
            .map(|v| {
                let end = ((self.steps * HOP + SEE - 1) * STEP + FFT) as f64 / RATE as f64;
                self.steps += 1;
                (end, self.warp.step(&self.phrase.template, v))
            })
            .collect()
    }

    /// Whether this moment is a new trigger.
    pub fn fires(&mut self, time: f64, distance: f32) -> bool {
        let yes = distance < self.phrase.threshold && time >= self.quiet_until;
        if yes {
            self.quiet_until = time + QUIET;
        }
        yes
    }

    /// The times at which it heard the phrase.
    pub fn listen(&mut self, chunk: &[f32]) -> Vec<f64> {
        let steps = self.distances(chunk);
        steps.into_iter().filter(|&(t, d)| self.fires(t, d)).map(|(t, _)| t).collect()
    }
}
