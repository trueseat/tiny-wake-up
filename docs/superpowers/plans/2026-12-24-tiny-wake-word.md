# Tiny wake word: plan

Spec: `docs/superpowers/specs/2026-12-24-tiny-wake-word-design.md`

- [ ] `features.py`: log-mel; streaming output equals whole-file output
- [ ] `detector.py`: trigger rule (smoothing, threshold, quiet period) and streaming `Detector`
- [ ] `data.py`: download sources, synthesize, augment, write feature arrays
- [ ] `train.py`: network, training, threshold choice, ONNX and int8 export, test report
- [ ] `cli.py`: `data`, `train`, `listen` (microphone or `--wav`), plus `test DIR`
- [ ] Measure against the goals, then sweep the width to see where accuracy breaks

Inputs to pin with tests: silence, audio shorter than a window, odd chunk sizes,
quiet versus loud audio, the phrase said twice, stereo or non-16 kHz files.
