//! The microphone thread. It holds the microphone only while the app is on screen and wants sound.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use ndk::audio::{
    AudioDirection, AudioError, AudioFormat, AudioInputPreset, AudioStream, AudioStreamBuilder, AudioStreamState,
};
use tinywake::{Listener, Phrase, RATE};

const BLOCK: usize = RATE / 20;
const SECOND: i64 = 1_000_000_000;
/// Left out at the start of a take, so the thump of the finger is not in it.
pub const READY: f32 = 0.7;
pub const SPEAK: f32 = 2.5;
/// Kept while listening, so that a miss can be saved after it happened.
const MEMORY: usize = 6 * RATE;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Want {
    Nothing,
    Take,
    Listen,
}

pub struct Wake {
    pub distance: f32,
    pub threshold: f32,
    pub clip: Vec<f32>,
}

pub struct State {
    pub want: Want,
    /// The last time the screen was drawn; without that the app is in the background.
    pub alive: Instant,
    pub level: f32,
    pub error: Option<String>,
    /// Seconds into the take being recorded.
    pub progress: f32,
    pub take: Option<Vec<f32>>,
    pub phrase: Option<Phrase>,
    pub sensitivity: f32,
    pub wakes: Vec<Wake>,
    /// Seconds listened since the screen last collected them.
    pub listened: f64,
    /// Distances and sound of the last seconds.
    pub recent: VecDeque<f32>,
    pub memory: VecDeque<f32>,
}

#[derive(Clone)]
pub struct Audio(Arc<Mutex<State>>);

impl Audio {
    pub fn start() -> Self {
        let audio = Self(Arc::new(Mutex::new(State {
            want: Want::Nothing,
            alive: Instant::now(),
            level: 0.0,
            error: None,
            progress: 0.0,
            take: None,
            phrase: None,
            sensitivity: 0.0,
            wakes: Vec::new(),
            listened: 0.0,
            recent: VecDeque::new(),
            memory: VecDeque::new(),
        })));
        let shared = audio.clone();
        thread::spawn(move || {
            loop {
                let want = shared.wanted();
                if want == Want::Nothing {
                    thread::sleep(Duration::from_millis(30));
                } else if let Err(e) = shared.run(want) {
                    let mut s = shared.lock();
                    s.error = Some(e);
                    s.want = Want::Nothing;
                }
            }
        });
        audio
    }

    pub fn lock(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wanted(&self) -> Want {
        let s = self.lock();
        if s.alive.elapsed() > Duration::from_secs(2) { Want::Nothing } else { s.want }
    }

    fn run(&self, want: Want) -> Result<(), String> {
        let mic = open(AudioDirection::Input)?;
        let mut listener = None;
        if want == Want::Listen {
            let mut s = self.lock();
            let phrase = s.phrase.clone().ok_or("Record some takes first")?;
            s.memory.clear();
            s.recent.clear();
            listener = Some((phrase.threshold, Listener::new(phrase)));
        }
        let mut take = Vec::new();
        while self.wanted() == want {
            let mut raw = [0i16; BLOCK];
            // SAFETY: the buffer holds BLOCK samples of the one channel of i16 that open() asked for.
            let n = count(unsafe { mic.read(raw.as_mut_ptr().cast(), BLOCK as i32, SECOND) })
                .map_err(|e| format!("The microphone stopped: {e}"))?;
            if n == 0 {
                return Err("The microphone gives no sound. Is another app using it?".into());
            }
            let sound: Vec<f32> = raw[..n].iter().map(|&x| f32::from(x) / 32768.0).collect();
            let level = (sound.iter().map(|x| x * x).sum::<f32>() / n as f32).sqrt();
            let mut s = self.lock();
            s.level = level;
            let Some((base, listener)) = &mut listener else {
                take.extend(sound);
                s.progress = take.len() as f32 / RATE as f32;
                if s.progress >= READY + SPEAK {
                    s.take = Some(take.split_off((READY * RATE as f32) as usize));
                    s.want = Want::Nothing;
                }
                continue;
            };
            listener.phrase.threshold = *base + s.sensitivity;
            drop(s); // the screen need not wait for the network
            let steps = listener.distances(&sound);
            let mut s = self.lock();
            s.listened += n as f64 / RATE as f64;
            s.memory.extend(&sound);
            let extra = s.memory.len().saturating_sub(MEMORY);
            s.memory.drain(..extra);
            for (time, distance) in steps {
                s.recent.push_back(distance);
                if s.recent.len() > MEMORY / 640 {
                    s.recent.pop_front();
                }
                if listener.fires(time, distance) {
                    let clip = s.memory.iter().skip(s.memory.len().saturating_sub(3 * RATE)).copied().collect();
                    s.wakes.push(Wake { distance, threshold: listener.phrase.threshold, clip });
                }
            }
        }
        Ok(())
    }
}

/// ndk 0.9 reports the number of samples read or written as an unknown error; this undoes that.
fn count(result: Result<u32, AudioError>) -> Result<usize, AudioError> {
    match result {
        Ok(n) => Ok(n as usize),
        Err(AudioError::__Unknown(n)) if n > 0 => Ok(n as usize),
        Err(e) => Err(e),
    }
}

fn open(direction: AudioDirection) -> Result<AudioStream, String> {
    let fail = |e| format!("Can't open the sound device: {e}");
    let stream = AudioStreamBuilder::new()
        .map_err(fail)?
        .direction(direction)
        .sample_rate(RATE as i32)
        .channel_count(1)
        .format(AudioFormat::PCM_I16)
        .input_preset(AudioInputPreset::VoiceRecognition) // the least processed sound every phone has
        .open_stream()
        .map_err(fail)?;
    if stream.sample_rate() != RATE as i32 || stream.format() != AudioFormat::PCM_I16 || stream.channel_count() != 1 {
        return Err("This phone doesn't give sound at 16 kHz".into());
    }
    stream.request_start().map_err(fail)?;
    Ok(stream)
}

/// Plays a sound without holding anything up.
pub fn play(sound: Vec<f32>) {
    thread::spawn(move || {
        let Ok(out) = open(AudioDirection::Output) else {
            return;
        };
        let raw: Vec<i16> = sound.iter().map(|x| (x.clamp(-1.0, 1.0) * 32767.0) as i16).collect();
        for part in raw.chunks(BLOCK) {
            // SAFETY: the pointer and the length are those of the slice; one channel of i16.
            if count(unsafe { out.write(part.as_ptr().cast(), part.len() as i32, SECOND) }).is_err() {
                return;
            }
        }
        // Stopping lets what was written play to its end.
        let _ = out.request_stop();
        let _ = out.wait_for_state_change(AudioStreamState::Stopping, 2 * SECOND);
    });
}

pub fn beep() {
    let n = RATE * 15 / 100;
    play(
        (0..n)
            .map(|i| {
                let fade = (i.min(n - i) as f32 / 400.0).min(1.0);
                0.25 * fade * (std::f32::consts::TAU * 880.0 * i as f32 / RATE as f32).sin()
            })
            .collect(),
    );
}
