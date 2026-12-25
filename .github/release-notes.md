Teach a device to wake up to your phrase in your voice by saying it a few times. No training, no cloud. The network has 1,715 parameters.

**Android** (10 or newer, 64-bit ARM): download the `.apk` file below, open it, and allow installing from this source. Record 3 to 5 takes and tap "Start listening". If you have an earlier test build, uninstall it first.

**ESP32, S3, C3, C6**: there is no ready-made firmware, because it is built with your own recordings. See [ESP32 in the README](https://github.com/trueseat/tiny-wake-up#esp32).

**Computer**: see [Python in the README](https://github.com/trueseat/tiny-wake-up#python).

### Know before you use it
- About 0.4 false triggers per hour of continuous speech, so it is for trying out, not for an always-on product.
- It mostly answers to the voice that taught it, but that is not security.
- The ESP32 firmware has run only in an emulator, not yet on a real board or with a real microphone.
- The code is Apache-2.0. Some synthetic voices used to train the network are licensed for non-commercial use only; see [NOTICE](https://github.com/trueseat/tiny-wake-up/blob/HEAD/NOTICE).
