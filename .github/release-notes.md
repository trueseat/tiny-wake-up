Teach a device to wake up to your phrase in your voice by saying it a few times. No training, no cloud. The network has 1,715 parameters.

**Android** (10 or newer, 64-bit ARM): download the `.apk` file below, open it, and allow installing from this source. Record 3 to 5 takes and tap "Start listening". If you have an earlier test build, uninstall it first.

**ESP32, S3, C3, C6**: there is no ready-made firmware, because it is built with your own recordings. See [ESP32 in the README](https://github.com/trueseat/tiny-wake-up#esp32).

**Computer**: see [Python in the README](https://github.com/trueseat/tiny-wake-up#python).

### New in 0.2.1
Fixes false wakes from "hey Google", "okay Google" and nearly anything else after recording takes in a room with background noise. That noise was learned as part of the phrase. Do not use 0.2.0.

### New in 0.2
The network was trained again, using only material that allows commercial use. Version 0.1 used some voices that do not. Your saved takes still work.

### Know before you use it
- About 0.5 false triggers per hour of continuous speech, so it is for trying out, not for an always-on product.
- Similar phrases, such as "Hej Kasia" for "Hej Ada", often set it off.
- It mostly answers to the voice that taught it, but that is not security.
- The ESP32 firmware has run only in an emulator, not yet on a real board or with a real microphone.
- On real voices it misses more clean takes than 0.1 did in the same test (7.1% against 3.8%), and as many in noise.

### Licence
Apache-2.0, also for commercial use. If you pass it on, keep the credits in [NOTICE](https://github.com/trueseat/tiny-wake-up/blob/HEAD/NOTICE).
