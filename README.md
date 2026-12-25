# tiny-wake-up

Teach a device to wake up to **your phrase in your voice** by saying it a few times.
There is no training step and no cloud.

- **Tiny:** a network of 1,715 parameters, about 2.5 KB.
- **Any phrase:** it was built around the Polish "Hej Ada", but it learns what you record.
- **Runs on** a computer (Python), an Android phone and an ESP32 (both all in Rust).

| I want to… | Go to |
|---|---|
| try it on a phone | [Android app](#android-app) |
| put my phrase on a small board | [ESP32](#esp32) |
| use it on a computer | [Python](#python) |
| understand it | [How it works](#how-it-works) and [How it was built](#how-it-was-built) |
| know if it is good enough | [How well it works](#how-well-it-works) and [Limits](#limits) |

## Android app

For Android 10 or newer, 64-bit ARM. Record 3 to 5 takes, tap "Start listening" and say the
phrase now and then. Tap "It missed me" or "False alarm" when it gets something wrong. "Save
and share" makes a zip with your takes, the sound around every wake and miss, and a log.
The app has no internet permission and uses the microphone only while it is on the screen.

```
export ANDROID_HOME=...            # needs an NDK, build-tools 35.0.0, platform 35
rustup target add aarch64-linux-android
rust/app/build.sh                  # makes rust/target/apk/aarch64/tinywake.apk
```

This signs with a test key that is public, so it is for trying out only. For a release, make
your own key once, outside the repository, and keep a backup. Updates need the same key.

```
keytool -genkeypair -keystore ~/tinywake.keystore -alias tinywake -keyalg RSA -keysize 4096 \
    -validity 10000 -dname "CN=tinywake"
export TINYWAKE_KEYSTORE=~/tinywake.keystore
read -rs TINYWAKE_KEYSTORE_PASSWORD && export TINYWAKE_KEYSTORE_PASSWORD
rust/app/build.sh
```

**Release from GitHub.** Save the key as two repository secrets, once:

```
base64 < ~/tinywake.keystore | tr -d '\n' | gh secret set TINYWAKE_KEYSTORE_BASE64
gh secret set TINYWAKE_KEYSTORE_PASSWORD
```

Then push a tag that matches the version in `rust/Cargo.toml`, such as `v0.2.1`. GitHub runs the
tests, builds and signs the app, and drafts a release for you to check and publish. To try the
build without a release, start the "Release" workflow by hand.

## ESP32

You need an ESP32, ESP32-S3, ESP32-C3 or ESP32-C6 board and an I2S microphone, such as the
INMP441. Record your takes in the Android app, tap "Save and share", and move the zip to
your computer. The computer learns the phrase; the board only listens for it.

**1. Wire the microphone**

| Microphone | ESP32 | S3, C3, C6 |
|---|---|---|
| VDD | 3V3 | 3V3 |
| GND and L/R | GND | GND |
| SCK | GPIO 26 | GPIO 4 |
| WS | GPIO 25 | GPIO 5 |
| SD | GPIO 33 | GPIO 6 |
| LED with a resistor (optional) | GPIO 2 | GPIO 7 |

Other pins: change `pins!` in `rust/esp/src/main.rs`.

**2. Install the tools, once**

```
cargo install espflash
cargo install espup && espup install     # only for ESP32 and ESP32-S3
```

**3. Upload, with the board on USB**

```
rust/esp/flash.sh esp32s3 path/to/your.zip
```

The first word is `esp32`, `esp32s3`, `esp32c3` or `esp32c6`. Instead of the zip you can give
a folder of wav files (16 kHz, one channel, 16 bits). The board then prints:

```
check: stored take heard, distance 0.180, threshold 0.341
check: listening takes 3% of the processor
listening
WAKE at 12.4 s, distance 0.301
```

The check plays one of your takes to the recogniser, so it works even without a microphone.
Every 10 seconds it also prints how loud the sound was and how close it came to the phrase.
If it wakes too often, put `SENSITIVITY=-0.02` in front of the command; if it misses you, `0.02`.

The firmware contains one of your takes and the pattern learned from all of them, so treat a
built firmware file like a voice recording.

| | ESP32 | ESP32-S3 | ESP32-C3 |
|---|---|---|---|
| Processor used, estimated in an emulator | 3% | 6% | 47% |
| Memory in use | 12 KB | 12 KB | 12 KB |
| Firmware size | 250 KB | 260 KB | 240 KB |

The C3 and C6 have no hardware for fractions, so they work much harder. Real boards will be
somewhat slower than these estimates; the first lines the board prints give the true figure.

**This has run only in Espressif's emulator, not yet on a real board or with a real
microphone.** The C6 version was built but not run.

## Python

```
pip install -e .
tinywake enroll                      # records 3 takes from the microphone
tinywake enroll a.wav b.wav c.wav    # or uses recordings, one take each
tinywake listen                      # microphone
tinywake listen --wav file.wav       # or a file
```

If it fires too often, enroll again with `--sensitivity -0.02`; if it misses you, try `0.02`.

## Good takes

- Record 5. Compared with 3, that cut misses in noise from 19% to 12% in a test with 54 people.
- Use the voice, room and microphone you will really use.
- Say it a little differently each time: faster, quieter, from further away.
- Pick a phrase of about a second or longer. Very short ones work worse.
- One person per phrase. All takes are averaged into one pattern.

## How it works

```mermaid
flowchart LR
    A[Sound] --> B[12 loudness bands<br>every 20 ms]
    B --> C[Tiny network<br>1,715 parameters]
    A --> D[26 plain<br>sound features]
    C --> E[46 numbers<br>every 40 ms]
    D --> E
    E --> F{Close to<br>your pattern?}
    G[Your takes] --> H[Your pattern<br>and threshold]
    H --> F
    F -->|yes| I[Wake]
```

**Sound becomes numbers.** Every 40 ms the last 0.4 s of sound becomes 46 numbers: 20 from
the network and 26 plain features that describe the shape of the sound. The network's part
stays similar when the same speech sound comes with noise or echo.

**Your takes become a pattern.** The sound of the room before and after the phrase is cut off. The takes, and noisy copies made automatically, are lined
up in time and averaged. The pattern for a one-second phrase is about 25 rows of 46 numbers.

**The threshold is set for your phrase.** The pattern is compared with 30 minutes of ordinary
Polish and English speech. The threshold is set just below the closest that speech comes.

**Listening is comparing.** Each new row is matched against the pattern with dynamic time
warping, which allows for speaking up to twice as fast or slow. Below the threshold, it wakes.

## How it was built

**1. A normal wake-word model came first.** It was trained for one fixed phrase, using synthetic
voices. It worked for that phrase only, and changing the phrase meant training again. So the
goal became: any phrase, from a few takes, with no training by the user.

**2. Is a network needed at all?** Comparing plain sound features with no network was already
good in quiet, but missed 22% in noise. Google's `speech_embedding` network (328,000 parameters)
missed 11%, but it is far too big and often fired on the same words in the wrong order.

**3. Copy the big one into a small one.** Small networks were trained to give the same output
as Google's. Copying alone got worse quickly as they shrank.

**4. Train on the real job.** The small networks were then tuned on the matching itself:
takes of the same phrase should be close after time warping, and other speech should be far.

**5. Many ideas, one bench.** Recurrent networks, pruning, fewer bits, shorter views, other
ways to combine takes and more were scored on the same recordings. The two cheapest ideas
helped small networks most: noisy copies of the takes, and adding the plain features back.

**6. Shrink until it hurts.** Lower scores are better:

| Parameters | 33,120 | 4,344 | 2,688 | 2,216 | **1,715** | 1,216 | 956 |
|---|---|---|---|---|---|---|---|
| Score | 33.2 | 36.0 | 38.1 | 38.5 | **38.0** | 41.3 | 45.0 |

The rule was fixed before the last two were scored: take the smallest within 2 points of
38.0. The weights were then stored in 8 bits.

**7. Train again on free material.** Version 0.2 repeats the training with only voices that allow
commercial use, checked down to the voices they were built from. Of four networks trained the
same way, the best on validation (38.2, against 38.3 for version 0.1) was kept.

**8. One final test.** Speakers and speech never used before were scored once, after all
choices were made. Those are the numbers below.

**9. Rewrite in Rust.** It gives the same numbers as Python to about five digits, and works on
sound as it arrives. For chips without hardware for fractions, the slowest step (the Fourier
transform) uses whole numbers, which more than halved the work on an ESP32-C3.

All experiments, including what failed: [`experiments/README.md`](experiments/README.md).

## How well it works

The final test: 3 takes, 6 hours of Polish and English speech, new speakers.

| | Real voices (100 people, two joined English words) | "Hej Ada" (16 synthetic voices) |
|---|---|---|
| Missed, clean | 7.1% | 4.0% |
| Missed, with echo and noise | 9.8% | 15.2% |
| Missed when another person says it | 69.5% | 72.7% |
| Fires on the two words swapped | 8.0% | not tested |
| False triggers per hour, average | 0.45 | 0.33 |
| False triggers per hour, worst phrase | 2.7 | 0.7 |

Version 0.1 used some training voices that do not allow commercial use. On the same test it
missed fewer clean takes of real voices (3.8%) and as many in noise (9.8%), with 0.38 false
triggers per hour. On the data used to choose the network, the two versions scored the same.

## Limits

- It learns your voice, not only the phrase. Each person needs their own takes.
- Phrases that start and sound alike set it off too: in a test with synthetic voices, "Hej Kasia", "Hej
  Adam", "Hej Ola" and "Hej mamo" together woke "Hej Ada" about one time in four.
- That is not security: some other voices do set it off.
- About 0.5 false triggers per hour of continuous speech is not yet good enough for an always-on
  device in a room with a TV.
- Real Polish phrases have hardly been tested: one recording, and a first try on a phone.

## What is where

| | |
|---|---|
| `src/tinywake/tiny.py` | the whole method in Python, with `tiny.npz` (the network) and `bank.npz` (ordinary speech, only for learning a phrase) |
| `rust/tinywake` | the same in Rust; without its `enroll` feature it runs on a microcontroller |
| `rust/app`, `rust/esp` | the Android app and the ESP32 firmware |
| `experiments` | everything that was tried, with results |
| `tests`, `rust/tinywake/tests` | `pytest` and, in `rust/`, `cargo test` |

`tinywake train` and `listen --model` belong to the first, fixed-phrase version.

The speech bank was computed from LibriSpeech, FLEURS and Multilingual LibriSpeech. The real
voices in the tests are from Google's Speech Commands.

## Licence

[Apache-2.0](LICENSE), also for commercial use. The network was trained only on material whose
licence allows that. Some of it asks for credit, so keep [`NOTICE`](NOTICE) with your copy.
