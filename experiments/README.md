# Version 0.2.1: room noise in the takes

A user reported that "okay Google" and "hey Google" woke it. `room_noise.py` found why: takes were
cut 30 dB below their loudest moment, so in a noisy room 1 to 2 s of noise stayed around a 0.6 s
phrase and became part of the pattern. Same voice for takes and tests, 34 synthetic voices (mostly
validation speakers), 5 takes of "Hej Ada", 16 other phrases and 4 similar ones ("Hej Kasia").

| Noise below the voice | Heard, old | Heard, new | Google, Siri, Alexa fire, old | new | Similar fire, old | new |
|---|---|---|---|---|---|---|
| 35 dB | 97.8% | 97.8% | 0.7% | 0.7% | 29.8% | 34.2% |
| 25 dB | 97.1% | 98.5% | 37.5% | 0.7% | 61.0% | 26.8% |
| 20 dB | 97.8% | 96.3% | 90.8% | 0.7% | 92.6% | 22.8% |
| 15 dB | 100% | 92.6% | 100% | 0.4% | 100% | 21.7% |
| 10 dB | 100% | 87.5% | 100% | 2.2% | 100% | 25.4% |

The held-back test was run again only to see that nothing broke: real 7.1% missed clean, 9.8% noisy,
0.45 false triggers per hour; Ada 4.0%, 15.2%, 0.33. The next section has the 0.2.0 numbers.

# Version 0.2: only voices that allow commercial use

Same network and training as 0.1, other synthetic voices (`voice_licences.py` checks them,
`clean_run.sh` trains). Four seeds; the best on validation was exported, then tested once.

| | Validation score |
|---|---|
| Seeds 0, 1, 2, 3 | 39.0, **38.2**, 38.3, 38.4 |
| Version 0.1, same data | 38.3 |

Held-back test (`final_test.py`), with the threshold `enroll` picks. The synthetic test voices
also changed, so 0.1 was scored again on the same data.

| | Real, 0.1 | Real, 0.2 | Ada, 0.1 | Ada, 0.2 |
|---|---|---|---|---|
| Missed, clean | 3.8% | 7.6% | 3.8% | 4.2% |
| Missed, noisy | 9.8% | 8.8% | 14.0% | 15.6% |
| Missed, other person | 68.3% | 69.6% | 72.7% | 74.5% |
| Swapped words fire | 8.5% | 8.0% | | |
| False triggers per hour | 0.38 | 0.46 | 0.36 | 0.30 |

The clean result on real voices is 16 misses of 210 against 8. Everything below is about 0.1.

# How small can it get?

Validation scores, lower is better, standard error about 1.4. The score combines
misses and wrong triggers over real and synthetic voices, averaged over phrases said
after quiet and after other speech. 8-bit weights. "Add-ons" are noisy copies of the
takes and 26 plain sound features.

| Parameters | Network alone | With add-ons |
|---|---|---|
| 33,120 | 37.3 | 33.2 |
| 4,344 | 42.5 | 36.0 |
| 2,688 | 45.3 | 38.1 |
| 2,216 | 44.9 | 38.5 |
| **1,715 (shipped in 0.1)** | 46.9 | **38.0** |
| 1,216 | 51.0 | 41.3 |
| 956 | 54.9 | 45.0 |

Rule fixed before the last two were scored: ship the smallest within 2 points of
38.0. Training was not equally long for every row. Many variants were compared on
this one validation set, so the best scores flatter a little.

The held-back test (`final_test.py`) was run once, on the shipped network only. With the
threshold set as in the table below: real clean 3.8, noisy 7.6, other person 60.6,
wrong word order 15.0; Ada clean 1.5, noisy 12.2.

Order: `long.sh` (training), `final_scores.py`, `final_export.py`, `final_test.py`.

# First round: can a tiny network recognise a phrase from 3 recorded takes?

Throwaway experiment code, run from the repository root. Order: `dist_data.py`
(teacher outputs), `student.py WIDTH MINUTES THREADS`, `evals.py FILE...`;
`bench2.py` scores plain matching and the Google model.

Percent of wake-ups missed when 6 h of Polish and English speech gives 3 false
triggers. "Real" is 100 people each saying two joined words (Speech Commands);
"Ada" is synthetic voices. Noisy means echo plus noise at 10 dB.
The sensitivity is set on the same 6 h, so these are optimistic.

| | parameters | real, clean | real, noisy | real, other person | wrong word order fires | Ada, clean | Ada, noisy |
|---|---|---|---|---|---|---|---|
| Plain matching (MFCC) | 0 | 1.0 | 21.9 | 84.8 | 54.0 | 1.2 | 22.6 |
| Google speech_embedding | 328,000 | 0.5 | 11.2 | 15.7 | 79.5 | 6.0 | 27.2 |
| Copy, width 128 | 107,168 | 1.4 | 26.9 | 17.4 | 53.0 | 8.3 | 23.7 |
| Copy, width 64 | 33,120 | 2.4 | 30.5 | 28.9 | 44.0 | 7.9 | 24.5 |
| Copy, width 32 | 11,456 | 1.9 | 42.1 | 27.7 | 44.5 | 7.9 | 32.4 |
| Copy, width 16 | 4,464 | 2.9 | 57.4 | 30.8 | 24.5 | 13.3 | 46.3 |
| Copy, width 64, longer training | 33,120 | 2.4 | 19.5 | 25.2 | 25.5 | 5.8 | 24.7 |
| Copy, width 32, longer training | 11,456 | 2.4 | 29.5 | 23.5 | 37.5 | 7.9 | 33.6 |

Copies had 8 minutes of training on one CPU core each; "longer" is 40 minutes on two.
Longer training helped with noise and other speakers, but not with telling similar
phrases apart: with one real take enrolled (`one_take.py`), similar phrases fired 14%
of the time before and 23% after for width 64.

# Do more takes help?

`more_takes.py`: 54 people saying two joined short English words, same test recordings for
every count, threshold chosen by `enroll`.

| Takes | Missed, clean | Missed, echo and noise | False triggers per hour |
|---|---|---|---|
| 1 | 23.8% | 28.6% | 0.52 |
| 2 | 14.8% | 18.7% | 0.56 |
| 3 | 14.4% | 18.9% | 0.59 |
| 5 | 12.5% | 11.7% | 0.56 |

Against 3 takes, 5 takes miss 7.3 points less in noise (standard error 3.0) and 1.9 less in
clean sound (1.8, so within chance).
