# tiny-wake-up

A wake-phrase detector you teach by saying the phrase a few times. There is no
training step. The network has 1,715 parameters (2,455 bytes of 8-bit weights).

```
pip install -e .
tinywake enroll                      # records 3 takes from the microphone
tinywake enroll a.wav b.wav c.wav    # or uses recordings, one take each
tinywake listen                      # microphone
tinywake listen --wav file.wav       # or a file
```

If it fires too often, enroll again with `--sensitivity -0.02`; if it misses you,
try `0.02`. Use the voice, room and microphone you will really use. Phrases of a
second or so work better than very short ones.

## Android app
`rust/` has the same recogniser in Rust, and an app to try it on a phone (Android 10 or
newer, 64-bit ARM). All of it is Rust; there is no Java or Kotlin.

```
export ANDROID_HOME=...            # needs an NDK, build-tools 35.0.0, platform 35
rustup target add aarch64-linux-android
rust/app/build.sh                  # makes rust/target/apk/aarch64/tinywake.apk
```

Record three takes, tap "Start listening", and say the phrase now and then. Tap "It missed
me" or "False alarm" when it gets something wrong. "Save and share" makes a zip with the
takes, the sound around every wake and miss, and a log. The app has no internet
permission and uses the microphone only while it is open on the screen.

The signing key in the repository is for test builds only. `cargo test` in `rust/` tests
the recogniser; `experiments/rust_check.py` compares it with the Python one.

## How it works
Sound becomes 12 loudness bands every 20 ms. The network turns them into one short
vector per 40 ms, which is joined with 26 plain sound features. Your takes, plus
noisy copies made automatically, are averaged into one template. Listening compares
the incoming vectors with the template, allowing for faster or slower speech.
All of this is numpy, in `src/tinywake/tiny.py`.

The network was trained to imitate Google's speech_embedding (328,000 parameters),
then tuned on the matching task itself.

`bank.npz` (1.6 MB) is used only while enrolling, to choose the threshold. It holds
vectors computed from 30 minutes of LibriSpeech, FLEURS and Multilingual LibriSpeech.

## How well it works
Held-back test, run once after all choices were made: speakers not used in training,
6 hours of Polish and English speech, 3 takes enrolled, threshold chosen by `enroll`.

| | Real voices (100 people, two joined English words) | "Hej Ada" (16 synthetic voices) |
|---|---|---|
| Missed, clean | 3.8% | 1.7% |
| Missed, with echo and noise | 9.8% | 16.2% |
| Missed when another person says it | 68.3% | 83.3% |
| Fires on the two words swapped | 8.5% | not tested |
| False triggers per hour, average | 0.38 | 0.34 |
| False triggers per hour, worst phrase | 2.5 | 1.0 |

## Limits
- It learns your voice, not only the phrase. Each person must enroll their own.
- That is not security: some other voices do set it off.
- No real Polish phrases were available for testing, apart from one recording.
- It has not been tried with a live microphone. The app was tested only in an emulator.
- 0.4 false triggers per hour of continuous speech is not yet good enough for an
  always-on device in a room with a TV.

Experiments and the sizes that were rejected: `experiments/README.md`.
`tinywake train` and `listen --model` belong to an earlier, fixed-phrase version.
