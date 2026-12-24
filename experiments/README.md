# Can a tiny network recognise a phrase from 3 recorded takes?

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
