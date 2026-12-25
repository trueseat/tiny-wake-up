# Tiny wake word: design

> Superseded: the project now recognises any phrase from a few takes. See the root README.

Approved in conversation on 2026-12-24. Items marked *(call)* were not discussed
with the owner; they are the builder's choices and easy to change.

## Intent
Explore how small a usable wake-phrase detector can be. First milestone: a live
microphone demo on a laptop. After that, shrink the model until accuracy breaks.

## Goals
- One fixed phrase: Polish "Hej Ada" (AH-da), chosen by the owner. Polish and English around it.
- Under about 50,000 parameters, about 50 KB as 8-bit.
- Under 0.5 false triggers per hour of ordinary audio, under 5% of wake-ups missed.
- Three commands: generate data, train, listen.
- Python for training, model exported to a portable format (ONNX).

## Non-goals (for now)
Several phrases, speaker recognition, microcontroller firmware, the Rust listener.

## Approaches
1. **Small convolutional network over a rolling window (picked).** Simple, small, easy to export.
2. Recurrent network. Cheaper per step, but harder to train, quantize and debug.
3. Small head on a pretrained speech embedding. Less data needed, but the
   embedding is over 1 MB, which defeats the point.

## Design
- 16 kHz audio, 40 log-mel bands, 10 ms hop. *(call)* The window is 1.5 s, not the
  1 s first proposed, so slow speakers fit.
- Network: depthwise-separable 1-D convolutions over time. It removes the window's
  mean level itself, so loudness does not matter.
- Scored every 80 ms; it fires when the mean of the last 3 scores passes a
  threshold, then stays quiet for 1.5 s.
- Training data: Piper voices in several languages saying the phrase, near-misses and ordinary
  sentences; LibriSpeech (English), FLEURS and MLS (Polish) as real speech; RIRS_NOISES for noise and room echo.
  Near-misses and ordinary sentences use the same voices as the phrase, so the
  model cannot learn "synthetic" as the cue.
- The listener and the evaluation share the same feature and trigger code.

## Evaluation
Voices, speakers, noises and rooms in the test set are never used in training or
for choosing the threshold. The threshold comes from the validation set.
Synthetic test voices are a stand-in: the real test is the owner's own recordings,
which `tinywake test DIR` scores.
