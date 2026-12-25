use crate::{FFT, Frame, HOP, Phrase, QUIET, RATE, SEE, STEP, Vector, dot, embed, mel};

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
        self.before = std::mem::replace(&mut self.last, now);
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
    audio: Vec<f32>,
    frames: Vec<Frame>,
    steps: usize,
    warp: Warp,
    quiet_until: f64,
}

impl Listener {
    pub fn new(phrase: Phrase) -> Self {
        let warp = Warp::new(phrase.template.len());
        Self { phrase, audio: Vec::new(), frames: Vec::new(), steps: 0, warp, quiet_until: 0.0 }
    }

    /// (time in seconds, distance to the phrase) for every step this chunk completes.
    pub fn distances(&mut self, chunk: &[f32]) -> Vec<(f64, f32)> {
        self.audio.extend_from_slice(chunk);
        let new = mel(&self.audio);
        self.audio.drain(..new.len() * STEP);
        self.frames.extend(new);
        let vectors = embed(&self.frames);
        self.frames.drain(..vectors.len() * HOP);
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
