use tinywake::{HOP, Listener, MODEL, Model, Phrase, RATE, SEE, STEP, distances, enroll, trim, vectors};

/// Repeatable numbers in 0..1.
struct Numbers(u32);
impl Numbers {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as f32 / (1 << 24) as f32
    }
}

/// Made-up speech: a buzzing voice whose tone changes every 80 ms.
fn babble(seed: u32, seconds: f32) -> Vec<f32> {
    let mut r = Numbers(seed.wrapping_mul(7919));
    let mut out = Vec::new();
    while out.len() < (seconds * RATE as f32) as usize {
        let tones: [f32; 4] = std::array::from_fn(|_| 150.0 + 3350.0 * r.next());
        out.extend((0..1280).map(|i| {
            let t = i as f32 / RATE as f32;
            tones.iter().map(|f| (std::f32::consts::TAU * f * t).sin()).sum::<f32>() * 0.05
        }));
    }
    out.truncate((seconds * RATE as f32) as usize);
    out
}

/// The phrase (0.9 s) from 0.5 s on in 2 s of hiss.
fn take(seed: u32, gain: f32) -> Vec<f32> {
    let mut r = Numbers(seed);
    let mut out: Vec<f32> = (0..2 * RATE).map(|_| 1e-3 * (r.next() - 0.5)).collect();
    out[8000..].iter_mut().zip(babble(1, 0.9)).for_each(|(o, x)| *o += gain * x);
    out
}

fn phrase() -> Phrase {
    enroll(&[take(10, 1.0), take(11, 0.6), take(12, 1.4)]).unwrap()
}

#[test]
fn one_unit_vector_every_four_frames() {
    let v = vectors(&babble(3, 2.0));
    let frames = (2 * RATE - 512) / STEP + 1;
    assert_eq!(v.len(), (frames - SEE) / HOP + 1);
    assert!(v.iter().all(|v| (v.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-3));
    assert!(vectors(&babble(3, 0.4)).is_empty());
}

#[test]
fn room_noise_is_not_part_of_the_phrase() {
    for noise in [0.004, 0.01, 0.03] {
        let mut r = Numbers(4);
        let mut audio = take(10, 1.0);
        audio.iter_mut().for_each(|x| *x += noise * (r.next() - 0.5));
        assert!(trim(&audio).len().abs_diff(14_400) < 1600, "{noise}: {}", trim(&audio).len());
        audio[..5000].fill(0.0); // some microphones start with pure zeros
        assert!(trim(&audio).len().abs_diff(14_400) < 1600, "{noise}: {}", trim(&audio).len());
    }
    assert!(trim(&[]).is_empty() && trim(&[0.0; 16_000]).is_empty());
}

#[test]
fn compact_forms_change_nothing() {
    let phrase = phrase();
    let again = Phrase::from_bytes(&phrase.to_bytes());
    assert_eq!((again.template, again.threshold), (phrase.template.clone(), phrase.threshold));
    let raw = MODEL.to_bytes();
    assert!(raw.len() < 3000, "{}", raw.len());
    let model = Box::leak(Box::new(Model::from_bytes(&raw)));
    let sound = take(5, 1.0);
    assert_eq!(Listener::with(model, phrase.clone()).distances(&sound), Listener::new(phrase).distances(&sound));
}

#[test]
fn trim_keeps_the_phrase() {
    assert!(trim(&take(1, 1.0)).len().abs_diff(14_400) < 800);
}

#[test]
fn hears_the_phrase_and_not_other_sound() {
    let audio = [babble(5, 4.0), take(7, 0.8), babble(6, 4.0)].concat();
    let times = Listener::new(phrase()).listen(&audio);
    assert_eq!(times.len(), 1, "{times:?}");
    assert!((5.0..6.2).contains(&times[0]), "{times:?}"); // it ends at 5.4 s
}

#[test]
fn chunk_size_does_not_matter() {
    let audio = [babble(5, 1.0), take(7, 1.0), babble(6, 1.0)].concat();
    let phrase = phrase();
    let whole = distances(&phrase.template, &vectors(&audio));
    let mut live = Listener::new(phrase);
    let parts: Vec<_> = audio.chunks(777).flat_map(|c| live.distances(c)).collect();
    assert_eq!(whole.len(), parts.len());
    assert!(whole.iter().zip(&parts).all(|(a, (_, b))| (a - b).abs() < 1e-3));
}

#[test]
fn unusable_takes_are_refused() {
    assert!(enroll(&[vec![0.0; RATE]]).unwrap_err().contains("too short"));
    assert!(enroll(&[&take(1, 1.0)[8000..9600]]).unwrap_err().contains("too short"));
    assert!(enroll::<Vec<f32>>(&[]).is_err());
}
