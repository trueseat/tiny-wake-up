# Research notes

From 24 research agents and 3 judges. Claims come from the linked pages and were not all checked.


## tcn

Per parameter, broadcast-residual blocks win. BC-ResNet-1 reaches 96.6% on Speech Commands v1 with 9.2k parameters. TENet6-narrow (inverted bottleneck) gets 96.0% with 17k, DS-CNN-S 94.4% with 24k, TC-ResNet8 96.1% with 66k. MatchboxNet's smallest published size is 77k. The current student is DS-CNN-style 1-D: at width 64, pointwise convolutions and the full-band first layer hold most of its weights.

I propose two encoders with the same 32-number, 80 ms output: a broadcast network (4,960 parameters) and a 1-D inverted bottleneck (6,976). I built both with random weights. Parameter counts, receptive fields and step times are measured; accuracy is not.

Published numbers are for closed-set classification of fixed words, not enrolment with DTW, so transfer is unproven. They also say nothing about similar phrases; that depends on the loss and hard negatives. Compare against width 16 (4,464) and width 32 (11,456) retrained with the identical new loss. BC-ResNet and TENet figures come from tool-extracted ar5iv text, not my own reading of the tables.

### BC-Tiny: broadcast-residual encoder with time striding

Replace the 1-D separable student with a 2-D/1-D broadcast-residual network. It keeps a frequency axis with 8-20 channels, does the temporal and pointwise work on the frequency-averaged signal, and adds that back to all bands. Unlike the original BC-ResNet, it strides time by 8 in total and uses no padding in time, so it streams and emits one vector every 80 ms.

- Size: 4,960 (instantiated and counted; about 5 KB of 8-bit weights plus quantisation scales). With one block per stage: 3,920.
- Evidence: BC-ResNet-1: 9.2k parameters, 96.6/96.9% on Speech Commands v1/v2. That matches TENet12 (100k, 96.6%) and TC-ResNet14-1.5 (305k, 96.6%). Paper ablation: a 1-D ResNet with 27.3k parameters gets only 95.0/95.7; a plain 2-D ResNet with 7.9k gets 94.8/94.9. Replacing sub-band normalisation with BatchNorm drops 96.6/96.9 to 96.1/96.5 (7.8k), and removing the 2-D frequency residual gives 96.2/96.5. So a small frequency axis plus sub-band normalisation earns its few weights. At these widths the pointwise layers cost only 64-400 weights each, against 1,024 at student width 32.
- Risk: About 4x slower per training step than the 1-D option, so it may be undertrained in 20 minutes; also compare at equal steps. Heavy time striding and the smaller 32-mel input differ from the published network, so its accuracy may not carry over. Sub-band norm folds into per-band scales at inference: small, but it needs custom export and 8-bit code. The time average over frequency may weaken cues that separate similar vowels (Ada/Ola).
- Sources: https://ar5iv.labs.arxiv.org/html/2106.04140, https://ar5iv.labs.arxiv.org/html/2010.09960, https://arxiv.org/html/2601.16316v1

### IBB-16: narrow 1-D inverted bottleneck with long kernels

Keep the cheap 1-D form, but carry only 16 channels between blocks, expand to 32 inside each block for a long depthwise convolution (kernel 9), and replace the full first convolution (32 x width x 4 weights) with a depthwise plus pointwise pair.

- Size: 6,976 (instantiated and counted; about 7 KB of 8-bit weights). Fusing BatchNorm into the convolutions removes a little more.
- Evidence: TENet6-narrow (16-channel inverted bottlenecks) gets 96.0% with 17k parameters, against 94.4% for DS-CNN-S with 24k and 96.1% for TC-ResNet8 with 66k. A 2025 microcontroller study reports the inverted-bottleneck TKWS-2 at 4.6k parameters with F1 86.5-88.8, against 86.0-91.2 for a 46.5k DS-CNN (13 and 63 time-step settings differ in the gap: the DS-CNN leads on the longer input). Long depthwise kernels are cheap: kernel 9 instead of 5 adds only 128 weights per 32-channel block. The current stem costs 4,096 weights at width 32, over a third of that model; the replacement costs 640. MatchboxNet shows weak returns from size: 77k to 93k parameters gained 0.30 points on v2.
- Risk: Published gains are on fixed-word classification. The 16-channel bottleneck may discard the detail needed for unseen phrases. ReLU after the narrow sum can lose information; if training stalls, drop that ReLU. Without a frequency axis it has no built-in tolerance to pitch or vocal-tract shift, so other-speaker misses may stay high.
- Sources: https://ar5iv.labs.arxiv.org/html/2010.09960, https://arxiv.org/html/2509.07051v1, https://arxiv.org/pdf/1904.03814, https://arxiv.org/pdf/2004.08531


## bcresnet

Probably yes at 3-10k parameters, but nobody has shown it for DTW streaming, so test it directly. In the BC-ResNet paper, a 9.2k 2-D/1-D hybrid beat a 27.3k 1-D ResNet by 1.2-1.6 points; sub-spectral normalisation (SSN) gave about 0.4 of that for about 1.4k parameters. The evidence is closed-vocabulary. In few-shot use a 10.9k BC-ResNet is weak: 14.1% (1-shot) and 35.6% (10-shot) accuracy at 1% false alarms on Speech Commands. So architecture alone will not fix the detector; the loss and data matter more. Two further cautions: one study saw BC-ResNet lose 5.1 points at int8, and it needs about 3.5x our multiplies at equal size. Both proposed networks were instantiated here (shapes, parameters and MACs checked, no training). They keep the 76-frame window, 80 ms hop and 32 outputs, so evaluate() works unchanged. Run proposal 1 first, against the width-16 1-D network with the same loss, batches and steps.

### BC-tiny: strided BC-ResNet embedder with 4-band SSN

Replace the 1-D Student with a small BC-ResNet. Unlike the original, it also strides in time (8x total) and uses no temporal padding, so it is a drop-in: 76 frames in, one 32-number vector every 8 frames. Loss, data and DTW stay the same.

- Size: 4,392 (about 4.4 kB of int8 weights before bias/scale overhead), 0.57 M MAC per second of audio. Variants: 2,992 (0.37 M), 7,504 (0.69 M), 10,056 (1.06 M). Equal-size control: current Student width 16 = 4,464 (0.16 M); width 24 = 7,640 (0.27 M). All counted by instantiating the modules.
- Evidence: BC-ResNet paper, Speech Commands v1/v2 accuracy: BC-ResNet-1 96.6/96.9 at 9.2k; ResNet-1D 95.0/95.7 at 27.3k; plain ResNet-2D 94.8/94.9 at 7.9k. So 2-D convolution alone does not win; the broadcast residual plus SSN does. Without SSN: 96.1/96.5 at 7.8k; with the parameters given back as width: 96.2/96.7 at 9.1k, so SSN beats width. Without the 2-D residual and SSN: 95.4/95.7. Few-shot (EdgeSpot paper, distillation + sub-centre ArcFace, 1-/10-shot accuracy at 1% false alarms on Speech Commands): BC-ResNet-1 (10.9k) 14.1/35.6, BC-ResNet-2 (30.6k) 25.8/53.4, ResNet15 (480k) 44.3/75.4. It works but falls steeply with size. In our 1-D net the first convolution mixes all 32 bands with 32*w*4 weights (4,096 of 11,456 at width 32); 2-D shares those weights across frequency. Inference, not evidence: that sharing may help with other speakers (small formant shifts) and band-limited noise.
- Risk: About 3.5x the multiplies of the equal-size 1-D net, and depthwise 2-D convolution is slow on CPU, so 20 CPU-minutes gives fewer steps; at equal time 1-D could win. The paper trained 200 epochs. Time striding and only 5 blocks are my changes and untested. Int8: an RP2350 study reports BC-ResNet (13,450 params) falling 97.81 -> 92.73%, versus 97.06 -> 93.13% for DS-CNN, with larger intermediate buffers; the authors did not isolate the cause. SSN folds into per-band scale and offset, so it costs parameters at deployment (4 pairs per channel) and cannot fold into one shared convolution. Averaging over frequency may blur the vowel cues that separate Ada from Ola.
- Sources: https://arxiv.org/pdf/2106.04140, https://ar5iv.labs.arxiv.org/html/2106.04140, https://raw.githubusercontent.com/Qualcomm-AI-research/bcresnet/main/bcresnet.py, https://ar5iv.labs.arxiv.org/html/2103.13620, https://arxiv.org/pdf/2601.16316v1, https://www.mdpi.com/2076-3417/16/15/7844

### 2-D stem on the 1-D network (cheap hybrid)

Keep our 1-D separable trunk, but replace its first full-band convolution with one small shared 2-D convolution, then flatten channels x bands and normalise each channel-band separately (the same as SSN with one frequency row per sub-band). Frequency awareness is bought once, at the input, with no broadcast blocks.

- Size: 5,432 (6 stem filters, trunk width 24; 0.20 M MAC/s) versus Student width 20 = 5,972 (0.21 M). Smaller: 2,864 (4 filters, width 16; 0.11 M). Larger: 8,104 (6 filters, width 32; 0.28 M), against Student width 32 = 11,456 (0.40 M). Counted by instantiating the modules.
- Evidence: The stem saves many weights: at width 32 the current first convolution costs 4,096; the new stem plus its 48->32 projection costs 120 + 1,536. That is 29% fewer parameters and 32% fewer multiplies at the same trunk width. SSN alone helps on speech: res8 94.1 -> 95.4% (111k -> 113k) and res15 95.8 -> 96.8% (239k -> 243k), though those BN baselines were copied from an earlier paper; in the BC-ResNet paper, adding SSN to a 2-D ResNet gave 94.8 -> 95.5% (7.9k -> 9.4k). 1-D is not hopeless at this size: TKWS-2 reaches 88.8% F1 at 4.6k where DS-CNN has 86.0-91.2% at 46.5k. This exact hybrid is my own design with no direct published result. It also isolates the question: if it matches BC-tiny, the gain comes from the shared 2-D stem, not from broadcasting.
- Risk: The gain may be only the parameter saving, with no accuracy gain. Six 5x4 filters with frequency stride 4 leave 8 coarse bands and may lose vowel detail; if so, try frequency stride 2 with 4 filters (64 flattened channels), which costs somewhat more. Moderate reward but low risk: multiplies are no higher than today, and the int8 path is ordinary convolution plus BatchNorm.
- Sources: https://ar5iv.labs.arxiv.org/html/2103.13620, https://arxiv.org/pdf/2106.04140, https://arxiv.org/pdf/2509.07051


## rnn

I found no published 2-12k-parameter recurrent model for few-shot custom phrases, so both proposals are bets. Findings:
- SVDF is nearly what the student already is: a rank-1 filter in time plus a bottleneck. Nothing new to gain.
- FastGRNN is the best-supported tiny gated cell: "Hey Cortana" F1 97.8 at 1 KB, against 97.6 for a 24 KB GRU. That was a fixed keyword.
- Mamba results are at 0.5M+ parameters and rely on running backwards too; one-directional drops to 78.3%. Skip it.
- At 350-600k parameters, recurrent models do not beat convolution (GRU 96.3-97.2, TC-ResNet 97.4).

Recurrence can buy long context at almost no parameter cost. It probably will not fix similar phrases; the training loss must do that. Its new risk is that earlier speech leaks into the numbers matched against the takes. Test each against a same-size conv network with the same loss and minutes. All parameter counts are my arithmetic; nothing was run.

### Conv front + one FastGRNN cell (about 4.9k)

Keep a narrow strided conv front with short context (about 0.3 s). Replace the later conv layers, which supply the 0.76 s window, with one FastGRNN cell running once per 80 ms. DTW matching stays the same.

- Size: 4,850 at width 24 (about 4.9 KB at 8 bits). Pointwise 32->24 + BN 816; three separable blocks 744 each = 2,232; FastGRNN-24 1,202; output 24->24 600. Control arm with a standard GRU-24 (3,600): 7,248. Width 16 variant: 2,658 (output 16->16).
- Evidence: FastGRNN paper, Table 3: Hey Cortana F1 97.83 at 1 KB (low-rank, sparse, quantized) and 98.19 at 8 KB uncompressed, against GRU 97.63 at 24 KB. Google-12: 92.10% at 5.5 KB and 93.18% at 57 KB, against GRU 93.15% at 248 KB. The gate reuses W and U, so the cell costs about a third of a GRU: 1,202 against 3,600 here. Caution: these are fixed-keyword classifiers, not few-shot. In the streaming-KWS paper GRU fell from 97.2% (non-streaming) to 96.3% when trained statefully for streaming, so carrying state has a cost. A GRU query-by-example system reached 1.76% misses clean and 5.28% in 10 dB babble at 0.3 false alarms/hour (internal English set), but with 292k parameters and attention.
- Risk: State carried from earlier speech changes the embedding, so takes recorded in silence may not match a phrase said mid-sentence; this is why random preceding context is needed. State may drift over hours, and 8-bit rounding builds up in the loop, so test quantized over the full 6 h stream. Steps later in a phrase may memorise the voice. Published wins are against other recurrent nets, not against small conv nets.
- Sources: https://arxiv.org/pdf/1901.02358, https://arxiv.org/pdf/2005.06720, https://ar5iv.labs.arxiv.org/html/2102.07061

### Decay-filter network (real-time diagonal SSM) with adaptive loudness front (about 3.2k)

Replace every depthwise time filter with one learned decaying oscillation per channel (S4D-style, linear, no gates), and replace the fixed log with PCEN, a recurrent automatic gain step. Memory length no longer costs parameters.

- Size: 3,176 at width 20 (about 3.2 KB at 8 bits). Pointwise 32->20 + BN 680; 4 blocks of 540 (time filter 5x20=100, mix 400, BN 40) = 2,160; output 20->16 336. PCEN adds 5 shared scalars (3,181). Running state is only 2 numbers per channel per block, 160 in all, plus 32 for PCEN.
- Evidence: Each time filter costs 5 numbers per channel, the same as today's 5-tap filter, but remembers hundreds of ms instead of 50 ms at full rate. So the gain is context per parameter, not a smaller layer. S4D is listed at about 96% on 35-word Speech Commands, but at 306k parameters (seen only in a search excerpt). A 3,238-parameter conv model with 32 mel bands got 94.99% on Speech Commands v2, and 1,702 parameters got 92.11%, so useful speech features do fit at this size. PCEN cut misses by about 14 points at 0.1 false alarms/hour against log-mel on a hard far-field car set, with no real size cost; noise is our main weakness as size falls (19.5% at 33k to 29.5% at 11k). Warning: SVDF at 40k matched a 1.85M baseline in clean speech (1.52% vs 1.46%) but not on noisy query logs (35.3% vs 12.1%), so tiny models lose most in noise.
- Risk: Linear decays blur fast sounds, so one-phoneme differences may get worse; if so, keep plain 5-tap filters in block 1. PCEN can drop steady vowels and depends on the level before the phrase, which matters for takes recorded in silence; it also needs random gain in training. No evidence was found for state-space models this small; PCEN is the better-supported half. Sixteen output numbers may be too few to separate similar phrases; try 24 (3,344 parameters).
- Sources: https://ar5iv.arxiv.org/html/1607.05666, https://arxiv.org/html/2609.20070, https://arxiv.org/pdf/1812.02802, https://arxiv.org/html/2508.07363v1, https://arxiv.org/pdf/2208.04933 (search excerpt only, not opened; S4D form itself is from memory)


## svdf

Pointwise (channel-mixing) matrices and the first convolution hold most of today's weights: 9,216 of 11,456 at width 32. SVDF attacks exactly those: a per-node feature filter, then a per-node time filter, a nonlinearity and a linear bottleneck. Google reports an always-on SVDF stage of about 13K parameters, and a 40K model near a 1.85M baseline on clean speech (1.52% vs 1.46% misses) but far worse on noisy query logs (35.3% vs 12.1%). So expect size savings, with noise as the weak point. I propose (1) a new 5.2k SVDF encoder and (2) shrinking the existing 11k checkpoint to 5.3k by SVD, then fine-tuning. Both keep the current 76-frame window, 80 ms hop, 32 outputs and DTW. Compare both with the present network at width 18 (5,198 parameters), same loss, data and minutes. I found no published SVDF result for user-recorded phrases, so transfer is untested. Parameter counts are my hand arithmetic; nothing was run.

### SVDF-bottleneck encoder, about 5.2k parameters

Replace the Student network with 4 SVDF blocks (32 nodes, linear bottleneck 12). Front end, 76-frame window, 8-frame hop, 32-number output and DTW stay unchanged.

- Size: 5,208 trainable; 5,080 after folding batch norm into weights and biases (about 5.1 kB at 8 bits, plus quantisation scales). Trainable by block: 1,728 + 1,056 + 992 + 1,408 + 24 output biases. Streaming state: 32 x (7+6+4+5) = 704 values (704 bytes at 8 bits). About 0.2M multiply-adds per second, half of it in the first feature filter. Smaller variant with 24 nodes and bottleneck 8: 3,112 trainable.
- Evidence: Alvarez & Park (1812.02802) Table 1, misses at 0.1 false accepts/hour: the 40K SVDF model gets 1.52% clean and 2.09% accented, vs 1.46% and 2.03% for a 1,850K baseline. The same model is much worse on high-pitched voices (23.7% vs 14.4%) and query logs (35.3% vs 12.1%). They cite an always-on first stage of about 13K parameters and say SVDF pairs well with linear bottlenecks. Training the 40K model end to end beat two-stage training (1.52% vs 2.80% clean), which supports training directly on the metric loss. In Rybakov et al. (2005.06720) Table 2, SVDF reaches 96.9% on Speech Commands V2 with 354K parameters, equal to a depthwise-separable CNN with 490K; TC-ResNet reaches 97.4% with 365K. SVDF is therefore competitive, not clearly the best. These are fixed-keyword results at larger sizes.
- Risk: A bottleneck of 12 may discard fine phoneme contrasts, worsening the similar-phrase problem. Google's own small SVDF degraded sharply in noise. There are only 4 nonlinear layers against 6 now. The control differs slightly in output size (32 vs 24).
- Sources: https://arxiv.org/pdf/1812.02802, https://arxiv.org/pdf/2005.06720, https://raw.githubusercontent.com/google-research/google-research/master/kws_streaming/layers/svdf.py

### SVD-shrink the trained width-32 network, then fine-tune

Start from the existing data/distill/s32.pt (11,456 parameters). Replace the first convolution by a rank-1 SVDF pair and each of the 5 square pointwise matrices by a rank-6 product, initialised by SVD, then fine-tune with the metric loss.

- Size: 5,312 trainable: first convolution 4,096 -> 1,152 (32 x (32+4)); five pointwise matrices 1,024 -> 384 each; the rest unchanged. Rank 8 gives 5,952; rank 4 gives 4,672. About 5.3 kB at 8 bits before quantisation scales. Temporal state is the same as the current width-32 network, because the new layers inside the pointwise matrices need no memory; the first layer keeps 3 past frames of 32 projected values.
- Evidence: Nakkiran et al. (Interspeech 2015) cut a 243,072-parameter keyword network to 85,379 by per-node low-rank filters; the abstract reports 75% fewer parameters without loss (note the table itself implies about 65%). In their network the top 5 singular values of each input filter held over 97% of the variance. Starting from an SVD of the trained large network beat random initialisation at the same size, and per-node factorisation beat ordinary matrix factorisation despite fewer parameters (85K vs 102K). An equally small network made by cutting layer width was about 25% worse (relative). Here, longer training of width 32 already cut noisy misses from 42.1% to 29.5%, so inheriting that training matters when each run has only 20 minutes.
- Risk: The pointwise matrices of an already small network may be close to full rank, so rank 6 could lose much more than in the paper, whose evidence covers only a wide input layer. Rank-1 on 4-frame filters is probably safe, but that is my judgement. The comparison is unfair unless the inherited training time is counted. The teacher's weakness on similar phrases is inherited and must be undone by the triplet loss.
- Sources: https://www.isca-archive.org/interspeech_2015/nakkiran15_interspeech.pdf, https://arxiv.org/pdf/1812.02802


## sharing

At width 32 the current 11,456-parameter network spends 4,096 on the first layer, 5,120 on five pointwise layers and 1,056 on the output. Sharing only the blocks therefore cannot get far below 7k, so both proposals also make the first layer separable.

Evidence from image models: sharing works if each repeat keeps its own batch norm, and clearly fails if batch norm is shared. A shared network beat a narrower unshared one of equal size, but lost to an unshared one of the same width. I found no keyword-spotting or query-by-example paper using a recursively applied convolution block, so transfer to this task is a hypothesis.

Proposal 1: one block applied nine times, 6,784 parameters at width 48. Proposal 2: the same with shuffled groups, 2,752 to 3,872 parameters. Neither is likely to fix similar-phrase false triggers by itself; that depends on the metric-learning negatives. Compare both against unshared networks of equal size.

### One block, nine times (recursive separable network)

Replace the five separate depthwise-separable blocks with one shared depthwise kernel set and one shared pointwise matrix, applied 9 times. Each application has its own batch norm. Make the first layer separable too.

- Size: Width 48: 6,784 (first layer 1,664 + its BN 96; shared depthwise 144; shared pointwise 2,304; nine BNs 864; output depthwise 144 and projection 1,568). About 6.8 kB at 8 bits, slightly more if biases use wider integers. Width 32: 4,064. Width 64: 10,016, against 33,120 today at that width.
- Evidence: Recurrent convolution study (CIFAR-10 / CIFAR-100 error): 4 unrolls with independent BN gave 7.65 / 30.33%, shared BN 21.00 / 54.52%. An unshared network of the same size (1.26M) but half the width gave 8.32 / 31.54%; the full-width unshared one (5.02M) gave 6.86 / 28.35%. So expect to beat equal size, not equal width. ThriftyNets reused a single convolution with its own BN per step and reports over 91% on CIFAR-10 with under 40K parameters; 20-40 repeats were about equal, while 10 and 50 were worse. These are image results on dense convolutions, not speech.
- Risk: One matrix must serve three time scales; if it underfits, use one P per stride stage (w=48: 11,392 parameters for 3 matrices). Nine sequential steps train slower per update than five, and 20 minutes may not be enough. Per-step BN statistics can drift between clean and noisy batches, so mix both in every batch. Sharing may offer nothing over the narrower unshared control; run (b) decides that.
- Sources: https://ar5iv.arxiv.org/html/1902.09809, https://arxiv.org/abs/2007.10106, https://ar5iv.labs.arxiv.org/html/2007.10106, https://ar5iv.labs.arxiv.org/html/2006.05066

### Recursive block with shuffled groups (under 4k parameters)

Proposal 1, with the shared pointwise, the first-layer pointwise and the output projection each split into 4 groups, and a channel shuffle after every grouped pointwise layer.

- Size: Width 64, 4 groups: 3,872 (stem 128+512+BN 128; shared depthwise 192; shared pointwise 1,024; nine BNs 1,152; output depthwise 192, projection 544). Width 48, 4 groups: 2,752. The existing unshared width-16 network has 4,464.
- Evidence: ShuffleNet at fixed compute: its smallest model (13 MFLOPs) went from 57.1% error with 1 group to 54.2% with 4 and 52.7% with 8; the authors say smaller models benefit more from groups. Shuffling is needed: without it the 8-group small model had 56.5% error against 52.7%. That comparison fixed compute, not parameters, and used images. The size target is relevant because the current width-16 copy (4,464) misses 57.4% in noise against 42.1% for width 32 with the same 8-minute training. Separately, a keyword spotter with shared-weight self-attention reached 4.19% error on Speech Commands with 12K parameters, comparable to a 239K ResNet, which shows sharing (of a different kind) can work for speech.
- Risk: Batch norm becomes the largest single item (1,152 of 3,872), so more repeats or more width stop being cheap. Grouping the stem by neighbouring bands delays mixing low and high frequencies, which may hurt vowels and noise robustness; ungrouping only the stem costs 1,536 more at width 64. Grouped 1-D convolutions can be slow in PyTorch on CPU, giving fewer updates in 20 minutes. Most likely outcome is worse noisy recall than proposal 1, in exchange for 43% fewer parameters.
- Sources: https://ar5iv.labs.arxiv.org/html/1707.01083, https://ar5iv.labs.arxiv.org/html/2007.10106, https://ar5iv.arxiv.org/html/1902.09809, https://www.isca-archive.org/interspeech_2019/bai19_interspeech.html


## grouped

In student.py the parameter count is 5w^2 + 197w + 32, which reproduces 33,120 and 11,456. At width 32 the pointwise layers are only 45% of the weights. The input layer (4,096) and output projection (1,056) are another 45%, so grouping only the pointwise layers cannot get far below 6k: factorise the ends too.

Best evidence: grouped pointwise layers halved a keyword spotter (122k to 62k) for 0.2 points on Speech Commands v1. In ShuffleNet, smaller networks gained most from groups, but only with shuffle.

Proposal 1 is the main bet: keep width 64, use groups and shuffle, giving 8.7k (g=4) or 5.6k (g=8). Proposal 2 has the same size but uses block-circulant weights.

I found no published test of either idea for few-take phrase matching, or below 10k parameters. Neither directly fixes the similar-phrase weakness; the metric-learning loss must do that. I ran no training.

### Shuffled grouped network (wide but sparse)

Keep width 64, but make all five pointwise layers grouped with a channel shuffle. Also factorise the dense input layer and group the output projection. Same 76-frame window, 80 ms hop, 32-number output and DTW.

- Size: Width 64, g=4: 8,672 (pointwise 5,120; depthwise 1,600; batch norm 768; input 640; output 544). After folding batch norm into the weights: 8,288, about 8.3 kB at 8 bits. Width 64, g=8: 5,600, folded 5,216. Width 48, g=4: 5,584. Width 32, g=4: 3,136. Compare with today's 33,120 / 11,456 / 4,464.
- Evidence: (1) Keyword spotting: grouped pointwise layers (groups alternating 2 and 3) cut 122k to 62k parameters, with accuracy going from 96.6% to 96.4% on Speech Commands v1 and 97.4% to 97.3% on v2 (1911.02086). (2) ShuffleNet at equal compute: the smallest model (0.25x) improved from 57.1% error at g=1 to 54.2% at g=4 and 52.7% at g=8. Removing the shuffle at g=8 raised error from 52.7% to 56.5% (1707.01083). That comparison is on images and at equal compute, not equal parameters. (3) Our own results: noisy misses grow from 19.5% at width 64 to 29.5% at width 32, so width seems to matter, and this keeps width at about a quarter of the size. For scale, BC-ResNet-1 reaches 96.6% with 9.2k parameters, but on fixed keywords.
- Risk: Each output sees only 16 (g=4) or 8 (g=8) channels per layer. There are only five mixing layers, so g=8 may lose detail needed to separate similar phrases. The network may need more steps than 20 minutes allows. Activation memory stays that of width 64 (twice width 32), so RAM does not shrink with weights. The published evidence is for classification with fixed classes, not open phrases.
- Sources: https://ar5iv.labs.arxiv.org/html/1911.02086, https://ar5iv.labs.arxiv.org/html/1707.01083, https://arxiv.org/html/2106.04140v4

### Block-circulant pointwise layers at the same size

Use the same skeleton as proposal 1, but make every pointwise matrix dense and block-circulant: each b x b block stores one row of b numbers. Every output sees every channel, so no shuffle is needed. This tests whether sharing weights beats removing connections.

- Size: Width 64, b=8: 5,600 (each 64x64 pointwise layer stores 512 numbers). Width 64, b=4: 8,672. Both match proposal 1 exactly, so the comparison is fair. Batch norm scales cannot be folded into circulant weights, so ship them separately (384 numbers): 5,600 stays 5,600.
- Evidence: (1) Block-circulant LSTM for speech: block size 8 made the model 7.6x smaller for +0.32 points phone error rate; block size 16 gave 14.6x for +1.23 (C-LSTM, 1803.06305). (2) Keyword spotting with structured layers, at 1 false alarm per hour: rank-1 Toeplitz-like layer with 3,348 parameters missed about 8.2%, fully circulant 10.2%, rank-32 bottleneck 6.8% using about 33x the parameters of the rank-1 layer (1510.01722). So a fully circulant matrix is too rigid, which argues for small blocks (4 or 8). Those models were far larger than ours, so the benefit here is unproven. A butterfly-style alternative (Monarch, 2204.00595) needs two block-diagonal factors: at width 64 and 8 blocks that is 1,024 numbers per layer, the same as g=4, so it is not a separate proposal.
- Risk: It saves storage only: at these sizes FFT is not worthwhile, so inference costs as many multiplications as dense width 64, about 8x the pointwise work of g=8. Rigid sharing may hurt a network this small. 8-bit rounding errors repeat b times per block and may matter more. If it only ties with the grouped version, prefer the grouped one: it is faster and simpler.
- Sources: https://ar5iv.labs.arxiv.org/html/1803.06305, https://ar5iv.labs.arxiv.org/html/1510.01722, https://ar5iv.labs.arxiv.org/html/2204.00595


## quant

Quantisation shrinks bytes, not parameter count. My reading: 4-bit weights with 8-bit activations are close to free, and ternary costs something but may beat a narrower 8-bit net of equal bytes.

Evidence:
- 4-bit KWS showed no loss.
- 2-bit weights plus 2-bit activations lost about 5 points; 8-bit activations stayed near full precision at any weight width.
- Speaker embeddings, the closest task to ours: error rises about 0-8% (relative) at 4 bits, 23-49% at 2 bits and 90-214% at 1 bit.

So keep activations and depthwise filters at 8 bits, and skip binary.

Computed sizes, including 4 bytes per channel for bias and scale:

| Width | 8-bit | 4-bit | Ternary (2-bit packed) |
|---|---|---|---|
| 64 | 34.0 KB | 18.6 KB | 10.9 KB |
| 32 | 11.9 KB | 6.8 KB | 4.3 KB |
| 16 | 4.8 KB | 2.8 KB | 1.9 KB |

None of the cited results covers DTW matching on unseen phrases or networks this small, so transfer is unproven.

### W4A8: 4-bit weights by fine-tuning with learned step sizes

Fine-tune the already trained float network with 4-bit fake-quantised weights in the first conv and all pointwise convs, 8-bit weights in the depthwise convs, and 8-bit activations. Architecture, embedding size and DTW matcher do not change.

- Size: Count unchanged. Width 32: 11,456 params, 10,240 weights at 4 bits (5,120 B) + 800 depthwise at 8 bits (800 B) + 224 channels x 4 B for bias and scale (896 B) = 6.8 KB, against 11.9 KB at 8 bits. Width 48: 12.1 KB, the same bytes as width 32 at 8 bits with about 1.8x the weights. Width 64: 18.6 KB against 34.0 KB.
- Evidence: Fixed-point QAT on Speech Commands v2 (2303.02284, Table 4; page extraction left the row/column labels ambiguous): float 90.7%; 4-bit weights with 8-bit activations 93.1% (ACR) or 91.5% (SQWD); 4/4 bits 91.8% or 91.3%. Speaker embeddings, the closest published task to matching vectors (2406.05359, VoxCeleb1-O EER, float to 4-bit weights): ResNet34 0.888 to 0.930, ResNet101 0.670 to 0.670, DF-ResNet110 0.713 to 0.681, DF-ResNet179 0.622 to 0.670. LSQ on ImageNet ResNet-18: 70.5 float, 71.1 at 4 bits. These are much larger networks than ours or different tasks. My inference: with bytes fixed, width 48 at 4 bits should beat width 32 at 8 bits, because in the repo table noisy misses fall from 42.1% to 30.5% going from width 32 to 64.
- Risk: Low. Small nets have less redundancy than those in the papers. The first conv sees raw log-mel, and LSQ kept first and last layers at 8 bits; if accuracy drops, try the first conv at 8 bits first (+2,048 B at width 32). DTW thresholds must be re-set for the quantised net, and takes must be embedded by the same quantised net. 4-bit storage usually needs unpacking to 8 bits at run time, so it saves flash, not necessarily speed.
- Sources: https://ar5iv.labs.arxiv.org/html/2303.02284, https://arxiv.org/html/2406.05359v3, https://ar5iv.labs.arxiv.org/html/1902.08153

### Wide ternary: ternary pointwise weights at twice the width

Weights in the first conv and pointwise convs become {-a,0,+a} with one scale a per output channel; depthwise weights and all activations stay at 8 bits. Use the saved bytes to double the width. Judge at equal bytes, not equal parameters.

- Size: Width 32 ternary: 10,240 weights x 2 bits = 2,560 B + 800 + 896 = 4.3 KB (3.7 KB if 5 ternary values are packed per byte), against width 16 at 8 bits = 4.8 KB with 4,464 params. Width 64 ternary: 33,120 params, 10.9 KB, against width 32 at 8 bits = 11.9 KB. Parameter count goes UP for the same bytes, so this helps only if bytes are the metric.
- Evidence: For: Ternary Hybrid Neural-Tree Networks (1903.01531) reached 94.13% in 10.54 KB against DS-CNN 94.4% in 22.07 KB on Speech Commands. That result uses Strassen-style ternary layers plus a tree, so it is supportive, not the same method. 2104.06666: with 8-bit activations accuracy is 'similar to the full precision model irrespective of the weight bit-width', while 2-bit weights AND 2-bit activations fall from 95.55% to 90.35%. So low-bit weights are cheap and low-bit activations are not. Against: speaker embeddings (2406.05359, VoxCeleb1-O) at 2-bit weights go 0.888 to 1.319 (ResNet34) and 0.670 to 0.824 (ResNet101), and at 1 bit to 2.133 and 1.271. That is why I propose ternary and not binary. The BiFSMN abstract, seen only in search results, claims a drop under 3% for a fully binary KWS net, which would be large for our error rates. Repo numbers give the room to win: at 8-minute training, noisy misses are 57.4% at width 16 and 42.1% at width 32, so ternary at width 32 wins at about 4.5 KB if it costs less than about 15 points.
- Risk: Medium to high. Embedding tasks lost 23-49% relative EER at 2 bits even with millions of weights; a 10k-weight net may lose more, especially on one-phoneme differences, which is already the weak point, so check the similar-phrase tests separately. Twice the width means about 4x the pointwise operations and 2x the activation memory. Per-channel overhead (4 B x 224 channels at width 32) is already about 21% of the file, which limits further gains from fewer bits.
- Sources: https://ar5iv.labs.arxiv.org/html/1903.01531, https://ar5iv.labs.arxiv.org/html/2104.06666, https://arxiv.org/html/2406.05359v3, https://ar5iv.labs.arxiv.org/html/1902.08153


## prune

Unstructured pruning can still pay below 30k parameters, but by about 2-3x, not 10x. I found no published test under about 20k parameters or on few-shot matching, so this is a hypothesis.

By my byte arithmetic, width 32 at 80% sparsity is about 4.1 KB including 4-bit indices. Dense width 16 is 4.4 KB, which gives a fair equal-size duel. Relative 4-bit indices cost 50% on top of each 8-bit weight. At 4-bit weights a 1-bit mask is better.

Learned channel pruning is not worth it: training the smaller dense shape from scratch usually matches it. Lottery-ticket rewinding adds training rounds and saves no bytes.

Do index-free fixed sparsity first. The first convolution costs 128 x width parameters: 46% of the width-16 model and 36% of width 32. Factorising it needs no indices.

Pruning also competes with 4-bit quantisation, which literature generally favours. Neither step addresses similar-phrase false triggers.

### Index-free sparsity: factorised first layer, optional grouped pointwise layers

Replace the dense first convolution (32 bands to w, kernel 4, 128w weights) with a pointwise 32-to-w layer plus a depthwise kernel-4 stride-2 layer (36w weights). Optionally split the five pointwise layers into 2 groups with a channel shuffle and spend part of the saving on width. The zero pattern is fixed in code, so no index is stored.

- Size: Counted like nparam, with BatchNorm included. Width 16: 4,464 -> 2,992. Width 24: 7,640 -> 5,432. Width 32: 11,456 -> 8,512. Width 40 with 2 groups: 8,712. With BatchNorm folded into one bias per channel, 8-bit sizes are about 2.9 KB (w16), 5.3 KB (w24) and 8.3 KB (w32).
- Evidence: Arithmetic from student.py: the first convolution holds 2,048 of 4,464 parameters at width 16 (46%), 4,096 of 11,456 at width 32 (36%) and 8,192 of 33,120 at width 64 (25%). It is the cheapest place to cut. Rethinking the Value of Network Pruning (arXiv 1810.05270) shows a chosen small shape trained from scratch matches channel pruning plus fine-tuning: CIFAR-10 ResNet-56-B 93.05 scratch (equal compute) vs 92.67 fine-tuned; ResNet-110-B 93.60 vs 92.69. So pick the shape by hand and train it once. Counter-evidence: Liberis and Lane (arXiv 2110.08350) report that differentiable channel pruning of DS-CNN on Speech Commands slightly beats the hand-found MicroNets at equal size (61.9K, 95.75% vs 63.6K, 95.40%), a gain of only 0.35 points, on models far larger than ours.
- Risk: The first layer becomes rank-limited: each channel gets one spectral shape times one time shape, so it cannot detect moving formants directly. That may hurt noise robustness or phoneme contrasts. Grouping weakens channel mixing at small widths. Differences of 1-2 points may be seed noise.
- Sources: https://arxiv.org/pdf/1810.05270, https://arxiv.org/pdf/2110.08350

### Equal-byte duel: width 32 pruned 80% vs dense width 16

Train width 32, gradually zero 80% of the weights in the first convolution, pointwise and output layers by magnitude, and store them as an 8-bit value plus a 4-bit zero-run each. Keep depthwise weights and biases dense. Compare with a dense model of the same byte size and the same total training time.

- Size: Original front, w32: 10,240 prunable weights -> 2,048 kept, plus 1,024 dense values, is 3,072 non-zeros. Size is about 4.1 KB with 4-bit run indices (before padding) or 4.35 KB with a bitmask. Dense w16 is 4.37 KB, dense w32 is 11.3 KB. At 4-bit weights for the pruned layers plus a bitmask: about 3.3 KB. With the factorised front from proposal 1: about 3.3 KB at 8 bits. A decoder of roughly 100-200 bytes of code (my estimate) is extra.
- Evidence: dCSR (arXiv 2111.12345) pruned DS-CNN keyword spotters: the small one stayed within 1% of dense accuracy at 80% sparsity, medium and large at 90%, so tolerance shrinks with size. On the small model, 4-bit relative indexing compressed best and needed 3.6% padding, while CSR and BCSR had significant overhead. That paper also reports MobileNetV2 on CIFAR-10 with storage counted: 93% sparse 92.69% at 695.7 KiB vs dense half-width 92.19% at 704.9 KiB. Zhu and Gupta (arXiv 1710.01878): on ImageNet, 90% sparse MobileNet scored 61.8% vs 50.6% for a dense one with the same 0.46M non-zeros, but note the sparse-vs-dense gap is larger for larger models, and that count excludes indices. The local gap leaves room: at 8 minutes of training, noisy misses are 42.1% at width 32 and 57.4% at width 16. Break-even by arithmetic: with 8-bit weights, 4-bit runs save space only above 33% sparsity and a bitmask above 12.5%. Counterpoint: Kuzmin et al. (arXiv 2307.02973) find quantisation generally beats pruning even when mask storage is ignored, so a 4-bit dense control is needed.
- Risk: At this size the margin may vanish: channels can die, tolerance is already lower for the small DS-CNN, and 20 minutes may be too short for prune plus recovery. Dense w32 at 4 bits (6.1 KB) or dense w24 at 4 bits (4.1 KB) may win with simpler code. RAM still follows width 32, not 16, and microcontroller speed may not improve: arXiv 2208.02765 found unstructured models hard to accelerate there.
- Sources: https://arxiv.org/pdf/2111.12345, https://arxiv.org/pdf/1710.01878, https://arxiv.org/pdf/2307.02973, https://arxiv.org/pdf/2208.02765


## frontend

At small widths the front end is the main cost. The first layer (32 bands x 4 frames x width) holds 2,048 of the 4,464 weights at width 16 (46%), and 36% at width 32. Published ablations find no significant loss going from 40 to 10 features and from a 10 to 20 ms hop. Hops of 30 ms or more do hurt. Log-mel and MFCC score alike, so I would not spend parameters on a DCT. I found no delta-feature ablation; the first convolution can compute deltas itself.

The caveat is noise: with 10 instead of 40 bands, accuracy fell about 3 points at 5 dB. PCEN costs 0-3 parameters and targets loudness and noise, so it is the natural partner. All cited evidence is fixed-word classification or few-shot, not recorded-take matching, so both proposals need testing. Both can be built from the stored 32-band arrays without extracting audio again. I ran no experiments.

### 12 bands at 20 ms

Replace the 32-band, 10 ms input with 12 bands every 20 ms, and the first layer Conv1d(32,w,4,stride=2) with Conv1d(12,w,2,stride=1). Everything after it is unchanged. It still sees 76 original frames and gives one vector every 8, so lab.evaluate, aligned() and the matching stay as they are.

- Size: Width 16: 4,464 -> 2,800 (about 2.8 kB at 8 bits, -37%). Width 32: 11,456 -> 8,128 (-29%). Saving spent on width at equal size: 12 bands width 20 = 3,892; 12 bands width 39 = 11,264. Counts are arithmetic from the layer shapes; the same formula reproduces the current 4,464.
- Evidence: Lopez-Espejo, IberSPEECH 2022 (10-word Speech Commands, residual CNN, 5 seeds): log-mel accuracy was 95.33% with 40 features and 95.34% with 10, but 93.00% with 5. With 10 features, hops of 10/20/30/40 ms gave 95.34/94.63/94.53/93.24%. The authors call 20 ms not significantly worse and 30 ms or more significantly worse. MFCC matched log-mel (95.24% at 10 features). Hello Edge's best searched models all use 10 MFCCs with 40 ms frames; its small DS-CNN uses a 20 ms stride and gets 94.4% in 38.6 KB. Counter-evidence in noise (arXiv 2211.10565, unseen noise, 40 -> 10 log-mel bands): 86.87 -> 83.94% at 5 dB, 91.92 -> 90.23% at 10 dB, 96.13 -> 95.07% clean. That is why I suggest 12 bands rather than 8.
- Risk: Telling similar phrases apart (one changed vowel or consonant) may need finer frequency detail than 10-word classification does, so watch near_family and real_noisy first. 20 ms averaging can blur stop bursts. Fixed step count is safer than wall-clock minutes for comparison, because the smaller input trains faster. Speech Commands results may not carry over to open phrases.
- Sources: https://www.isca-archive.org/iberspeech_2022/lopezespejo22_iberspeech.pdf, https://arxiv.org/pdf/2211.10565, https://ar5iv.labs.arxiv.org/html/1711.07128

### PCEN instead of log

Replace the log with per-channel energy normalisation: divide each band by its own slow running average, then apply a root. Use it on the 32-band input first, then on the 12-band input if that wins. Keep the network the same.

- Size: 0 extra if fixed, 3 extra if alpha, delta and r are trained as shared scalars. State is one running average per band (12-32 numbers).
- Evidence: Wang et al. (Google, arXiv 1607.05666): at 0.1 false alarms per hour, PCEN cut false rejects by about 14 points absolute against log-mel with multi-loudness training on far-field data. PCEN also beat log-mel on clean near-field data, and trained PCEN beat fixed PCEN. A single smoother with alternating slow/fast rates per band did as well as the full trained version. EdgeSpot (arXiv 2601.16316, few-shot keyword spotting, 40 bands) uses trainable PCEN with band-shared scalars and says that adding only PCEN improved cross-domain test performance, but it gives no separate number. The noisy case is this project's weak spot: 29.5% missed at 11k parameters against 2.4% quiet.
- Risk: The running average depends on what came before, so a take recorded after silence and the same phrase inside continuous speech look different; this could raise misses in live use. Training clips have only 0.76 s of quiet before the phrase, so the slow smoother (about 0.67 s) is barely settled. Quiet hiss gets lifted to the same level as other steady sound. The large published gain is for far-field audio with big loudness changes; 10 dB noise tests may gain less. The per-dimension centring already done before matching may remove part of the benefit.
- Sources: https://ar5iv.labs.arxiv.org/html/1607.05666, https://arxiv.org/pdf/2601.16316


## noise-norm

No source tests PCEN, RASTA or spectral subtraction with DTW on 3 takes, so both proposals are inferences to test. The best evidence is a 2026 small-KWS comparison. At a fixed false-alarm budget, subtracting the noise floor lost to plain log-mel. Giving the network the floor as an input helped, most of all on top of PCEN. Linear spectral subtraction was worse than doing nothing. RASTA lost to PNCC in every condition of the PNCC paper, so skip it.

1. Zero parameters: a front-end bake-off for MFCC+DTW, using a floored asymmetric noise tracker, PCEN and noise-matched templates.
2. About 224 extra parameters: trainable PCEN plus one noise-level channel in the width 16 and 32 nets.

Warning: the benchmark sets its threshold on clean speech only. Normalisers mainly fail by firing on noise, so add noisy and noise-only negatives first or results will look too good. Nothing was run.

### Zero-parameter noise-floor front-end for MFCC+DTW (small bake-off)

Keep the DCT and DTW as they are. Replace only the plain log compression with (A) fixed PCEN, (B) asymmetric floor removal with a floor on the result plus a power law ('PNCC-lite'), or (C) the current log-mel with templates mixed with the noise floor tracked live. Add noisy and noise-only negatives to the benchmark.

- Size: 0 learned. State is 32 to 64 floats. A and B use 3 to 5 fixed constants. C also re-computes the stored takes (keep them as 32-band mel, about 100 frames x 32 bytes each in 8-bit).
- Evidence: Plain MFCC+DTW is already best on clean same-speaker audio (1.0% missed), so noise (21.9%) is where a free front-end can help. It will not fix other speakers (84.8%).
- PNCC paper: better recognition than MFCC+CMN and RASTA-PLP in all tested noise and reverberation conditions. Results are curves for a full recogniser, not DTW.
- PCEN paper: about 14 points fewer false rejects than multi-loudness log-mel at 0.1 false alarms/h, far-field, with a trained network.
- UAV KWS paper (BC-ResNet-8, mean over SNRs): log-mel 81.2, CMN 83.5, PCEN 84.0, log-domain floor subtraction 83.2, linear spectral subtraction 79.1. With a clean-trained model, floor subtraction hurt (40.2 vs 54.0), and DTW with clean takes is closest to that case.
- Aalborg thesis: matching both the templates and the background model to the noise beat spectral subtraction and Wiener filtering in nearly all noise types. This supports C only partly, because C changes the templates alone.
- Risk: - Gain may be zero or negative: normalising removes the level cue and can fire on noise (in the UAV paper, 7.7 to 8.2 false alarms/h vs 0.8 at the same threshold).
- PCEN with a 0.4 s smoother also flattens steady vowels, and 'Hej Ada' is mostly vowels.
- The state differs between a take and live audio if the lead-in differs.
- C is the least certain: it recomputes templates and can match noise, and it matches only the template side.
- None of this helps with similar phrases or other speakers.
- Sources: https://arxiv.org/pdf/2609.31699, https://www.cs.cmu.edu/~robust/Papers/OnlinePNCC_V25.pdf, https://www.cs.cmu.edu/~chanwook/MyPapers/PNCC_INTERSPEECH_ver03.pdf, https://ar5iv.labs.arxiv.org/html/1607.05666, https://projekter.aau.dk/projekter/files/239498354/report.pdf

### Trainable PCEN plus one noise-level channel for the width 16/32 nets

Put a 3-number-per-band PCEN layer in front of the existing network, trained with it. Feed the average tracked noise level as one extra input channel, so the net still knows how loud the background is.

- Size: PCEN: 32 x 3 (a, d, r) = 96. Extra channel into the first Conv1d(32->33, w, k=4): 4*w = 128 at width 32, 64 at width 16. Total +224 at width 32 (11,456 -> 11,680, +2%) or +160 at width 16 (4,464 -> 4,624, +3.6%). One byte each in 8-bit. Feeding all 32 floor bands as channels would cost 4,096 at width 32, so avoid it.
- Evidence: Noise is where shrinking hurts most: 19.5% missed at 33k, 29.5% at 11k (longer training), 57.4% at 4.5k (short training), while clean stays at 2.4 to 2.9%.
- UAV KWS paper, 57k BC-ResNet-3: level-anchored floor channel raised mean accuracy from 75.9 to 79.2, and hit rate at 1 false alarm/h by 8.0 points at -10 dB and 2.1 at 0 dB, matching the 349k log-mel baseline.
- Same paper, 349k: PCEN plus floor channel was best (84.5% accuracy, 1.5% noise false-alarm rate) vs log-mel (81.2%, 3.6%). Subtraction alone fell about 9 points below log-mel at 0 dB and 1 false alarm/h.
- PCEN paper: trained PCEN consistently beat fixed PCEN far-field.
- EdgeSpot (few-shot KWS, about 128k parameters) uses trainable PCEN and reports 10-shot accuracy at 1% false alarms rising from 73.7 to 82.0%. That gain includes other changes; it says PCEN alone helped but gives no number.
The one-scalar channel is my cheaper version of their per-band channel and is untested.
- Risk: - The paper's gains are largest below 0 dB; at 10 dB SNR its front-ends differed by only 1 to 2 points, and the current noisy test is at 10 dB. The effect may be within seed noise.
- PCEN cost 1.5 points on clean speech there.
- The level channel can make embeddings of the same phrase differ between a quiet take and noisy use, which hurts DTW matching. The metric loss must pull clean and noisy versions together; drop the channel if run 3 is worse than run 2.
- Evidence comes from fixed-word classifiers with stationary rotor noise, not open-phrase matching. Changing noise and background speech will gain less.
- No help expected for similar phrases or word order.
- Sources: https://arxiv.org/pdf/2609.31699, https://ar5iv.labs.arxiv.org/html/1607.05666, https://arxiv.org/html/2601.16316v1


## gp2e

The loss should be applied to the DTW score the detector really uses, not to a pooled embedding. I found no keyword paper that does this, so it is a hypothesis. For embeddings, angular prototypical (AP) or InfoNCE is the safest base: it beats triplet and GE2E, needs only 2 clips per class, and needs no class weights for unseen phrases. AM-Softmax/ArcFace is close, but its class table suits closed vocabularies. I found no direct multi-similarity or SupCon test for keywords, and no loss comparison at 32 dimensions.

Batch content matters as well: confusable phrases must sit in the same batch. Plain keyword losses also give embeddings that barely change over time, which would explain weak word-order rejection.

Test proposal 1 first, then add proposal 2 as an extra term. Neither adds parameters to the shipped model. Nothing was trained here.

### DTW-AP: angular prototypical loss on the DTW score, with family batches

Replace or follow teacher copying with a loss on the same subsequence-DTW distance used in match.py. Combine an AP/InfoNCE ranking term with one global-threshold binary term. Put each phrase's near-miss versions (one phoneme changed, one word changed, words swapped) in the same batch.

- Size: Shipped size unchanged: width 32 = 11,456 (about 11 KB at 8 bits), width 16 = 4,464. The loss has only 4 training-time scalars, which are discarded. Run width 32 first; if it beats the 11k copy, run width 16.
- Evidence: (1) Speaker verification, same network (2003.11982, Thin ResNet-34, best setting of each loss, EER): AP 2.21, prototypical 2.34, AAM/ArcFace 2.36, AM-Softmax 2.40, GE2E 2.52, triplet 2.53. AP was best with 2 clips per class (2.21) and worse with 5 (3.00).
(2) User-defined keywords (2211.00439, 5-shot EER): AP pre-train + AP fine-tune 4.49, AM-Softmax + AM-Softmax 6.54, softmax + softmax 11.00. Mixed result: with no large pre-training, AM-Softmax (8.91) slightly beat AP (9.33).
(3) CLAD (2401.06485, audio-text, LibriPhrase EER easy/hard): InfoNCE 8.99/32.51, SoftTriple 28.74/41.95, triplet 32.75/44.36.
(4) Hard negatives: CORD-KWS (2609.31869) hard-negative EER went 14.94 to 13.66 with phone-edit negatives, and 12.74 to 11.46 with a binary detection term. LLM-Synth4KWS (2505.22995) used GE2E batches made of confusable words: confusable AUC (lower is better) improved 11.3%, but it was slightly worse at false-accept rates under 1%.
Training through DTW itself is my inference; those papers score pooled vectors.
- Risk: Only about 1,100 families, so it may overfit to synthetic voices; the source paper saw the same low-false-accept loss from TTS data. Mitigate with real speech negatives and the distillation term. Pushing one-phoneme changes apart can raise misses for other speakers or accents, so try hard-negative weight 0.3 if that happens. Averaging over the take dilutes a one-phoneme change, so gains may be larger for swapped words than for single sounds. BatchNorm statistics may shift with mixed synthetic and real batches; freeze them for the last 20% of steps.
- Sources: https://arxiv.org/pdf/2003.11982, https://arxiv.org/pdf/2211.00439, https://arxiv.org/pdf/2401.06485, https://arxiv.org/pdf/2609.31869, https://arxiv.org/pdf/2505.22995

### Aligned-step contrastive loss (TACos idea without its class table)

Add a per-step loss so each 80 ms vector identifies where it is in the phrase, not only which phrase it belongs to. Two voices saying the same phrase are aligned with DTW. Aligned steps attract; distant steps of the same phrase and time-reversed audio repel.

- Size: 0 extra in the shipped model. Unlike TACos, no trained centres even in training. Same 11,456 or 4,464 parameters.
- Evidence: TACos (2305.10816) reports that keyword-only losses give embeddings that are mostly constant over time, which weakens DTW. Test F-score with one global threshold: keyword loss 54.25%, plus position loss 64.65%; with time-reversed audio as extra classes 61.30% and 70.47%. Precision with both was 89.74%. Hand-made features scored 56.97%. This targets the repo's wrong-order firing (37.5% for the 11k copy, 25.5% for 33k). Caveats: that test is tiny (about 10 minutes of audio, 15 keywords), its network has 713k parameters, and it trains on the target keywords. Transfer to unseen phrases with 11k parameters is unproven.
- Risk: Each output already sees 0.76 s, so neighbouring steps overlap by about 90% and steps 3 apart by about 68%. Forcing them apart may cost noise robustness; if so, use a gap of 5 steps and weight 0.2. Repeated syllables create false negatives. Early misalignment can reinforce itself, hence the teacher warm-up. Reversed speech may be separated by unnatural cues, giving little gain on real word swaps.
- Sources: https://arxiv.org/pdf/2305.10816, https://arxiv.org/pdf/2404.14903


## softdtw

Training through the matcher is well supported, cheap here, and adds no parameters. A phrase clip is only about 21 steps, so DTW over all pairs in a batch is small.

1. Fine-tune the current small students with the exact match.py recurrence made soft. The loss makes a phrase in another voice score better than the best-matching point in near phrases and real speech.
2. First train steps along DTW paths between voices saying the same phrase (gold pairs from the synthetic families). This gives every step a gradient, where the matcher loss gives only a few.

Run order: 2, then 1, since pre-training before max-pooling helped clearly in published work. Start at 11,456 parameters, then 7,640 and 4,464.

I found no paper testing DTW-trained embeddings below 100k parameters. Nothing was run. Batch sizes and times are estimates. Neither proposal can fix confusions caused by one mismatched sound being averaged away over a long take; that needs a matcher change.

### Train through the real matcher (soft version of match.py, contrastive over phrases)

Keep the network and the shipped matcher. Replace the cosine-to-teacher loss with a contrastive loss on the DTW score itself, using the same three moves, the same division by take length, and a minimum over all end positions. The other clips, near phrases and background speech are scored at their best-matching point, which is what causes a false trigger.

- Size: No added parameters. Student size is 5w^2+197w+32: w=32 is 11,456, w=24 is 7,640, w=16 is 4,464 (about the same number of 8-bit bytes, plus scales).
- Evidence: - Few-shot video matching, same idea (learned per-step embeddings, relaxed DTW with free start and end, softmax over negative distances): 1-shot accuracy 73.0 against 69.2 for plain DTW and 67.8 for mean pooling on Kinetics; 42.8 / 39.6 / 35.2 on SSv2. Softmin smoothing of 0.05-0.1 worked best (arXiv 1906.11415).
- Soft-DTW: gradient cost is O(nm). For averaging, smoothing 0.001 beat the hard-DTW subgradient method on 97.47% of 79 UCR datasets, so smoothing helps optimisation (1703.01541).
- Max-over-window loss for wake words, about 118k-parameter LSTM: AUC reduced 67.6% against a DNN baseline when pre-trained with cross-entropy, 48.2% from random weights, 34.4% with cross-entropy only (1705.02411). So start from a trained student, not from random weights.
- A DTW triplet loss with a word-classification term has been published for speech (Shitov 2020). I saw only the search summary, not its numbers.
- Local reason: the present copies were never told that near phrases differ, and longer copying raised similar-phrase triggers from 14% to 23%.
- Risk: - Gradient reaches only steps on the chosen paths, so it can collapse or stall from random weights. Start from a trained student.
- Training sees minutes of negatives per batch, while the target is 3 triggers in 6 hours. Mine hard background crops once or twice with the current model.
- A one-sound change affects roughly 1-3 of 10-20 steps and is then averaged. This may push the network to exaggerate voice differences and hurt other-speaker misses. If real_other gets worse, lower w from 3 to 1.
- All positives are synthetic voices; real recordings may gain less.
- The published gains are from video or from far larger models.
- Sources: https://ar5iv.labs.arxiv.org/html/1906.11415, https://ar5iv.labs.arxiv.org/html/1703.01541, https://ar5iv.labs.arxiv.org/html/1705.02411

### Aligned-step contrast: match sound for sound along the DTW path, with order-aware negatives

Use DTW only to find which step of voice A corresponds to which step of voice B for the same phrase, freeze that path, and train each step to be close to its partner and far from other steps, including other positions of the same phrase. No gradient goes through DTW. Use alone or as the start for proposal 1.

- Size: No added parameters. Same sizes: 11,456, 7,640 and 4,464. Any training-only projection is thrown away.
- Evidence: - Training on DTW-aligned frames from pairs of the same word (correspondence autoencoder) raised same-different average precision from 18.3 to 65.3 in Spanish and 17.6 to 55.6 in Croatian, compared with raw MFCC, when the word pairs were known. With automatically discovered pairs it was only 28.6 and 26.9 (arXiv 1811.04791). We know the pairs exactly, because the families are synthetic. That network was much larger (eight 100-unit layers).
- Adding a loss for position inside the word (TACos) to a DTW few-shot spotter raised test F-score from 54.25 to 64.65, and from 61.30 to 70.47 when time-reversed segments were also used; HFCC features with DTW scored 56.97 (2305.10816). That network has 713k parameters, but the loss is dropped after training. It supports using wrong-order material as negatives, which is our wrong-word-order weakness.
- Every aligned step gets a gradient, unlike the max-pooling style loss.
- Risk: - Each step sees 76 frames (760 ms), so neighbouring steps overlap heavily and carry context. Contrast at 240 ms distance may be hard for w=16; widen the gap to 5 steps if the loss does not fall.
- A bad starting alignment teaches wrong pairs; limit it with fixed ends and refreshed paths.
- It never sees the final score, so alone it may leave similar-phrase triggers high. Expect the main gain in noisy and other-speaker misses.
- The evidence is from word discrimination and larger networks, not from false triggers per hour.
- Sources: https://ar5iv.labs.arxiv.org/html/1811.04791, https://ar5iv.labs.arxiv.org/html/2305.10816, https://ar5iv.labs.arxiv.org/html/1705.02411


## phoneme

Phone posteriors fed to plain DTW are not clearly better than learnt vectors. With the best distance for each, BUT's Czech bottleneck features beat Czech posteriors (minCnxe 0.585 vs 0.649, lower is better). The other languages were about equal or mixed. In DONUT, posteriorgram DTW barely beat raw filterbanks on confusable phrases (20.8% vs 24.2% EER). Decoding the takes to phone strings and scoring with CTC gave 7.8% from the same posteriors.

Phone labels do help as a training signal. A phoneme-level loss cut hard-phrase EER from 16.6% to 14.2% with audio enrolment.

So: (1) keep the embedding and add a phone head that is discarded after training, at no size cost; (2) test DONUT-style scoring, which attacks minimal pairs and word order directly. I found no published phone model under 100k parameters; the smallest I read about has 168k. Proposal 2 is therefore a real gamble at 7-11k. Neither proposal has been run.

### Throwaway phone head: metric loss plus CTC, only the embedding ships

Keep the current network and DTW matching. During training only, put a linear layer on top of the per-step embedding that predicts phones with CTC, alongside the existing metric loss. Drop that layer at export. Shrink the embedding from 32 to 16 numbers so the phone task has to fit into the shipped vector.

- Size: Shipped, by arithmetic from student.py: width 24, 16 numbers = 7,240 parameters (about 7.2 kB at 8 bits). Width 32, 16 numbers = 10,928. Width 16, 16 numbers = 4,192. The training-only head is 16x33+33 = 561 parameters and is discarded.
- Evidence: PLCL (2412.20805), audio enrolment on LibriPhrase Hard: adding the phoneme-level loss moved EER from 16.59% to 14.15%, while Easy stayed about the same (1.88% to 1.87%). The gain is therefore on confusable phrases, which is our weak spot. With text enrolment the change was 21.05% to 14.08%. That work uses a Whisper-Tiny encoder, so the effect at 7k parameters is unproven. BUT QUESST 2014, minCnxe with the best distance for each feature: bottleneck embeddings vs phone-state posteriors were 0.585 vs 0.649 for Czech and 0.658 vs 0.652 for Russian. This supports shipping the embedding and not the posteriors. ZeroSpeech 2017 shows phone supervision carries the needed information: across-speaker ABX error on 10 s files was 23.4% for MFCC, 11.9% for the best bottleneck system and 7.2% for the supervised posteriorgram topline.
- Risk: A 7k network may lack capacity for both tasks, so noise robustness could get worse. CTC on whole utterances also takes CPU time from the metric loss, so compare at equal minutes. eSpeak labels are citation forms, not what was really said. CTC puts its evidence in spikes, which may make DTW steps less smooth; if so, use frame-wise cross-entropy on the synthetic clips instead, if Piper phone durations can be obtained (not checked).
- Sources: https://arxiv.org/html/2412.20805v1, https://fit.vut.cz/research/group/speech/public/publi/2015/szoke_icassp2015_0005838.pdf, https://ar5iv.labs.arxiv.org/html/1712.04313

### Phone-string matching: decode the takes, score with CTC instead of DTW

The network outputs 33 phone probabilities every 40 ms. Each take is decoded into its few most likely phone strings (no text needed). Live sound is scored by how well it follows those strings, relative to the best free phone path. A take is then stored as about 5-15 bytes per string, and a changed or swapped phone costs an explicit penalty.

- Size: By arithmetic: width 24 with 33 outputs = 7,665 parameters (about 7.7 kB at 8 bits). Width 32 = 11,489. Scoring adds no parameters, only two or three tuned constants.
- Evidence: DONUT (168k-parameter GRU, 3 takes) on English-Fewshot, EER for confusable same-speaker negatives: DTW on filterbanks 24.2%, DTW on posteriorgrams 20.8%, decoded strings with CTC scoring 7.8%. For different-speaker non-confusing negatives: 19.3%, 11.0% and 3.7%. The gain came from scoring, not from the posteriors. On LibriSpeech-Fewshot, decoding the takes also beat supplying the true phone string on confusable phrases (21.0% vs 26.9% EER). Kim et al. (211k parameters, 3 takes), averaged over noise at 0.05 false alarms/h: misses fell from 8.70% to 4.19% (Hey Snapdragon) and from 19.9% to 10.13% (Hey Snips) against their DTW baseline. Warning on size, from DONUT: EER was 1.4% at 4M parameters, 3.7% at 168k and 5.7% at 186k with a worse phone error rate, so results follow phone accuracy.
- Risk: High. No source shows phone CTC working below 168k parameters. The one compact convolutional example I read (358k, separable causal TCN) still has 22.9% phone error on dev-clean. At 7-11k, decoded strings may be too unstable for short phrases such as "Hej Ada" (about 5 phones), where one wrong phone is 20% of the evidence. Noise will hurt most. Accents and speakers can yield different strings, so misses for other people may rise. A useful fallback is to use this score only to veto DTW hits from proposal 1, which needs the 561-parameter head to be kept.
- Sources: https://arxiv.org/pdf/1811.10736, https://ar5iv.labs.arxiv.org/html/1910.05171, https://huggingface.co/IOTEverythin/phoneme-wake-word


## minimalpairs

What the papers support:
- **Phoneme-swapped negatives help most.** AdaKWS EER fell from 15.91 to 7.16 when swaps were added; random plus nearest-word negatives gave only 18.80.
- **The number of different near-misses matters more than edit distance** (GraphemeAug), at about 10% of negatives.
- **Real synthesized near-misses beat spliced or masked audio, but combining all three is best** (Odyssey 2022).
- **Batch-hard sampling beats random** (mAP 0.62 to 0.72).

metric.py already has 12 family negatives per anchor (about 3% of negatives), similar to CORD-KWS (4 per 127). So I would not tune the ratio. Three things are missing: supervision of individual sounds, an absolute accept/reject loss, and variety, since each family has only one mutant.

Both proposals change only training, so the shipped model stays at 11,456 parameters (or 4,464). None of the papers tested models this small with audio-only enrolment, so the gains may not carry over. No experiment was run.

### Throw-away sound-recognition head (CTC) on the metric-learning baseline

Keep metric.py's SupCon loss and family batches. During training only, add a linear phoneme head on the 40 ms layer, trained with CTC on the phoneme strings already stored in the family files. Delete the head before evaluation. Reason: SupCon averages 8 points over the phrase, so a one-sound change moves only 1-2 of the 8 and gives a weak gradient. CTC makes every local sound count, in order.

- Size: Shipped: 0 extra (width 32 = 11,456 parameters, about 11.5 kB at 8 bits; width 16 = 4,464). Training only: about 2*(P+1)*(w+1), roughly 4k for w=32 and P=60 phonemes.
- Evidence: CORD-KWS ablation, LibriPhrase-hard EER: 14.94 baseline, 13.66 with phonetic hard negatives, 12.74 after adding a CTC head that is discarded after training. It argues that pooled contrastive loss gives no direct supervision of phoneme order. PLCL: removing the phoneme-level loss drops hard AUC from 92.45 to 86.71 with text enrolment, and from 92.95 to 90.82 with audio enrolment (EER 14.15 to 16.59). The audio-only case is ours, so expect the smaller gain. CORD's smallest model is 0.85M parameters, about 75 times ours.
- Risk: A 4k-11k network may not have room for phoneme recognition, so CTC could compete with SupCon and raise noisy misses; if so, decay lam to 0 over the last third. Labels are intended TTS phonemes, and voices may not realise foreign or mutated sounds correctly. Each output step sees 760 ms, so word-swap errors may remain whatever the loss.
- Sources: https://arxiv.org/pdf/2609.31869, https://arxiv.org/html/2412.20805v1

### Absolute accept/reject loss, then unlimited spliced near-misses

Arm A: add a binary accept/reject loss on 3-take enrolment scores with one global scale and offset, using family variants plus the hardest real-speech windows as negatives. Arm B: arm A plus new near-misses made on the fly by replacing a short span of a phrase's log-mel with sound from another phrase by the same speaker. No new TTS is needed.

- Size: Shipped: 0 extra (11,456 at width 32, or 4,464 at width 16). Training only: 2 scalars.
- Evidence: Arm A: CORD-KWS's calibrated BCE head was its largest single gain, hard EER 12.74 to 11.46, with easy EER slightly worse (0.51 to 0.57). Contrastive loss ignores a per-anchor shift in scores, while a detector needs a threshold. Arm B: in GraphemeAug (about 320k parameters, 10% of negatives replaced), hard-negative AUC rose from 96.9 to 98.8 and real confusables from 97.8 to about 99.0, with ambient AUC flat (99.65 to 99.63). Going from 10 to 10,000 different confusables mattered more than edit distance. We have about 1,000 one-sound mutants. AdaKWS: adding character swaps cut EER from 15.91 to 7.16. Odyssey 2022, false rejects at 1 false alarm/h on real confusing words: baseline 68.60, masking 63.63, concatenation 46.05, TTS 38.54, all three 16.87. So splices add to TTS negatives rather than replace them. Batch-hard over random negatives: mAP 0.621 to 0.719 (German) and 0.731 to 0.823 (Czech).
- Risk: Pushing one-sound changes apart can also push apart accents and speakers, raising real_other; if so, lower the family-negative BCE weight to 0.3. The donor span may sound the same as the original, giving wrong labels. Splices alone were weaker than TTS in the literature and raised false rejects on ordinary data there (0.417 to 1.67), so drop arm B if real_noisy worsens by more than 2 points. The control splices use a different speaker, so a speaker jump could become a cue; prefer same-gender or same-voice donors where available.
- Sources: https://arxiv.org/pdf/2609.31869, https://arxiv.org/html/2505.14814v2, https://arxiv.org/pdf/2309.08561, https://sites.duke.edu/dkusmiip/files/2023/03/odyssey2022_paper_76.pdf, https://ar5iv.labs.arxiv.org/html/2106.08686


## matcher

The current rule averages cosine cost over the whole take, so one wrong vowel is diluted. It also lets the stream skip every other 80 ms step for free; skipped take steps are already charged.

I propose two zero-parameter replacements that plug into lab.evaluate(match=...):
1. Blend the mean with the worst third of the aligned take, and charge skipped stream steps.
2. Penalise a moment that fits a different part of the take better than the aligned part. This targets word order.

I found no paper testing either rule on tiny-embedding DTW. Worst-phoneme evidence is mixed, so blend rather than use the pure worst.

Main limit: each vector sees 760 ms, about the length of the whole phrase, so one vowel is smeared over most steps. Test on existing 33k/11k checkpoints first; use the winning rule in the training loss only if it helps. I only checked the alignment code on random data; no accuracy was measured.

### Mean plus worst third, with skipped stream steps charged

Keep the DTW path search, but carry the per-step costs along the best path. Score = (1-beta)*mean + beta*(worst sliding third of the take). Add a charge when the path jumps over a stream step; match.py's `slower` move currently skips it for free. parts=2 gives the 'check each half' variant.

- Size: 0 learned parameters, 0 bytes of weights. Working memory: one extra m x 3-row history per take (m is about 10 steps). Three settings, fixed globally: beta, gap, parts.
- Evidence: Repo numbers show the weakness: swapped word order fires 25.5% (33k) and 37.5% (11k); similar phrases fire 23% with one real take (33k, longer training). Silaghi & Vargiya 2005 score a keyword by its worst phoneme (log probability / duration) and report 100% detection of their 100 best keywords at 0.5 false alarms/keyword/hour on 242 BREF sentences. Their mean-like double normalisation reached 100% at 0.3, while worst-phoneme was better at the lowest false-alarm rates. So the evidence is mixed, which is why this is a blend. SLiCK is indirect support for checking parts of a phrase: a training loss on phrase prefixes cut LibriPhrase-Hard EER from 14.1% to 11.1% (easy: 2.91% to 1.78%). It is a trained text-audio model, not DTW. TACos and multi-sample DTW use the same (1,1),(1,2),(2,1) steps as this repo, and TACos normalises by path length. Neither tests a worst-segment score.
- Risk: In noise, true wake-ups also have one bad stretch, so noisy misses may rise; this is why beta stays below 1. The 760 ms view smears one vowel over most of the steps, so gains on one-sound changes may be small until the network's view is shorter. Charging skipped steps may hurt slow speakers. Three settings tuned on a small validation set can overfit: choose once on the 33k model and confirm on the 11k model.
- Sources: https://www.isca-archive.org/interspeech_2005/silaghi05_interspeech.pdf, https://cs.fit.edu/media/TechnicalReports/cs-2005-09.pdf, https://arxiv.org/html/2409.09067v1, https://arxiv.org/html/2404.14903v2, https://ar5iv.labs.arxiv.org/html/2305.10816

### Right-place check: the take competes with itself

Before DTW, raise the cost of matching take step i to stream step j when some other part of the same take (at least 3 steps, 240 ms, away) fits j better. The DTW code itself is unchanged.

- Size: 0 learned parameters and 0 extra stored bytes; the competitors are the take's own steps. Two global settings: lambda and distance g. Extra compute is about m x m comparisons per 80 ms step (about 100 for a 10-step take).
- Evidence: This is my own idea; I found no paper testing it. It targets the measured failure directly: swapped words fire 25.5% (33k), 37.5% (11k) and 79.5% (Google 328k). In a swapped phrase most sounds are present but in the wrong place, and the current cost ignores whether another part of the take fits better. The nearest evidence supports order-aware training, not this rule: in TACos, adding time-reversed keyword segments in training raised test F-score from 64.65% to 70.47% (global threshold). KFC-KWS states that confusable phrases differ at only a few phoneme positions, while whole-utterance matching treats all frames equally.
- Risk: Little or no effect on one-vowel changes, because the wrong vowel need not resemble another part of the phrase; it mainly addresses word order. Adjacent vectors share most of their 760 ms view, so g=3 may still compare near-duplicates and noise could trigger the penalty for true wake-ups. Very short takes (under about 4 steps) have no competitors, so the rule does nothing there.
- Sources: https://ar5iv.labs.arxiv.org/html/2305.10816, https://arxiv.org/html/2606.10365


## scorenorm

The benchmark already sets a separate ideal threshold for each phrase on the 6 h it then scores. Normalising by phrase alone (z-norm, q-norm) therefore cannot change its miss rates, unless applied per take before the minimum. It only fixes threshold setting in real use. To lower the reported misses, a method must react to the incoming sound (t-norm, garbage model) or to the wrong version of the phrase (anti-templates).

Two cheap tests follow, neither needing network training:
1. Subtract each moment's similarity to a small garbage codebook inside DTW (about 2 KB).
2. Enrol shuffled copies of the takes as anti-templates, and predict the threshold from background statistics (0 network parameters).

Expect 1 to help noise and 2 to help word order. Neither directly fixes "Hej Ola"; that needs the planned metric learning. Published evidence is strong for threshold stability, but weak for gains at an ideal threshold. All papers cited were read as full-text PDFs. Nothing was run.

### Garbage codebook inside DTW (frame-level t-norm)

For each 80 ms step of the stream, measure how well it matches generic speech/noise centroids and subtract that from the DTW cost. A step then counts as a match only if it is closer to the take than to generic sound. The network is unchanged.

- Size: K=64 centroids x 32 values = 2,048 bytes at 8 bits (K=16: 512 bytes). One global weight, lambda. Runtime is 64 dot products of size 32 per 80 ms, about 26k multiply-adds per second. It could let the 11k network be tested against the 33k one (about 13.5 KB versus 33 KB).
- Evidence: (a) Few-shot DTW keyword spotting, Wilkinghoff et al.: codebook quantisation plus quantisation-error scaling raised average test F-score over -12 to 30 dB from 27.9 to 33.4 (hand-made features: 25.3). At validation-optimal thresholds it did not help (46.1 to 45.1), so the gain came from threshold stability. Their network has 713k parameters and simulated HF radio noise. (b) Rodriguez-Fuentes et al. scale each query row's costs to 0-1 over the test audio, call it a kind of test normalisation, and say it was 'key' to their best SWS 2013 result, but give no ablation. (c) Speaker verification, Matejka et al.: adaptive s-norm cut minimum DCF from 0.954 to 0.677 (about 29%) with a matched cohort, but only to 0.892 with a mismatched one. So the codebook must contain Polish, English and noisy audio. Subtracting inside DTW is my adaptation, not a published result.
- Risk: With an ideal per-phrase threshold the gain may be near zero, as in (a). A large K can contain centroids close to the wake phrase itself and raise misses, so watch K=256 and common words such as 'hej'. It does not separate Ada from Ola. The benchmark has only 100 real speakers, so small differences are noise; compare trial by trial with a paired bootstrap.
- Sources: https://arxiv.org/pdf/2510.15432, https://gtts.ehu.es/gtts/NT/fulltext/RodriguezSWS2014.pdf, https://fit.vut.cz/research/group/speech/public/publi/2017/matejka_interspeech2017_IS170803.pdf

### Shuffled-take anti-templates plus automatic threshold

At enrolment, cut each recorded take into parts, reorder them and embed the result. Use these as anti-templates: the stream must match the real takes better than the shuffled ones. Set the trigger level from the 3 takes and a small background set, instead of from 6 h of test audio.

- Size: 0 network parameters. Anti-templates are user data: a 1 s take is roughly 10-13 steps x 32 bytes, about 0.4 KB, so 6 anti-templates add about 2.5 KB and make DTW about 3 times as costly. Background set for enrolment only: 10 min x 750 steps/min x 32 bytes = 240 KB. It can live in the setup app, or be cut to 2 min (48 KB).
- Evidence: Kim et al. (211k-parameter model, 3 takes, 111 user models) split each query into 3 equal parts and use the 5 wrong orders as negatives. One global mixing weight gave 0.050 false alarms/hour for both 'Hey Snapdragon' and 'Hey Snips'. With 100 generic negatives the rates were 0.001 and 0.088, about 88 times apart. Misses for Hey Snapdragon at 6 dB fell from 17.77% to 3.95%. Their weight was tuned on the same 111 models, so this is optimistic. They used shuffles only to set thresholds; using them as live competitors is my extension. It targets the measured weakness directly: swapped word order fires in 25.5% (33k) and 37.5% (11k) of cases here.
- Risk: The benchmark's swapped negatives are built almost exactly like a 2-part swap, so its improvement will look too good; confirm on natural synthetic swapped phrases. Repetitive or very short phrases ('Ada' alone) give anti-templates close to the real phrase and can raise misses, hence the discard rule. It will not stop 'Hej Ola', where only one word differs. Three clean takes underestimate how much noisy speech varies, so P may set the threshold too tight; also try P from noise-augmented takes. A threshold for 0.5 false triggers/hour extrapolated from 10 min of background is uncertain, so the 90th percentile matters more than the average.
- Sources: https://arxiv.org/pdf/1910.05171, https://gtts.ehu.es/gtts/NT/fulltext/RodriguezSWS2014.pdf


## enrol

Both proposals add zero model parameters and need no training. They only change what is done with the 3 takes, so they should let a smaller network (11k or 4k) be used.
1) Make noisy copies of the takes at enrolment, align all copies to one take, and match with a per-step minimum instead of an average. This targets noise misses, which grow fastest as the network shrinks.
2) Build "anti-takes" by cutting and reordering each take, and reject sound that matches them as well as the take. This targets wrong word order only. It will not fix Hej Ola.
Advice against: plain averaging or DTW barycentres as the only template (lower F-score in the published test; saves only template bytes), and speed or pitch copies by default, because the matcher already allows 2x tempo and evidence for them is weak. Test feature mean/scale adaptation only as an ablation inside proposal 1.
Nothing was run; expected gains are guesses.

### Noisy-copy enrolment with one merged multi-sample template

At enrolment, embed each take clean plus simulated noisy copies. Warp all copies onto one reference take. At run time use one DTW whose local cost at each template step is the minimum over the copies. Do not average them into one vector sequence.

- Size: 0 network parameters. Template storage with 8-bit values: about 12-15 steps x 32 bytes = 0.4-0.5 KB per copy. 3 takes x (1 clean + 2 noisy) = 9 copies = about 4 KB; k-medoids to 4 vectors per step cuts it to about 2 KB. Run-time cost is about 15 x 9 x 32 = 4.3k multiplies per 80 ms and one DTW instead of three.
- Evidence: (a) Clean enrolment against noisy tests is a mismatch that enrolment copies reduce. Far-field text-dependent speaker verification (Qin et al. 2019, Table 3): EER 7.86% with the clean take; 6.83% with 1 simulated copy added; 6.66% with 5; 6.64% with 10; 6.60% with 20; 5.79% with real far-field enrolment. So 1-2 copies give most of the gain. This is speaker verification with embedding averaging, not wake words with DTW, so transfer is an assumption. (b) Averaging alone loses variability. Multi-sample DTW (Wilkinghoff and Cornaggia-Urrigshardt, 5 takes, test F-score on learned embeddings): separate takes 69.48, standard barycentre 59.26, altered barycentre 67.73, multi-sample minimum 69.43. On cepstral features: 58.82 / 42.44 / 49.54 / 58.08. So the merged minimum matches separate takes, while a barycentre costs 2-10 points on embeddings and 9-16 on cepstra. (c) Counter-evidence for pitch/resampling copies: Sarkar et al. got only 2.55% to 2.46% EER with score fusion, and 3.01% (worse) when pooled. (d) In this project noisy misses rise from 19.5% to 29.5% when going from 33k to 11k, while clean misses stay at 2.4%, so noise is what blocks the smaller size.
- Risk: Noisy copies pull the template toward generic noise, so low-SNR background may match and the threshold must drop, which cancels the gain; if so, keep only the 15 dB copy. The per-step minimum lets paths mix copies and may raise similar-phrase triggers. Two copies of one recording add no speaker variety, so the 23-25% misses for other speakers will probably not change. A test noise type close to the enrolment noise would flatter the result, hence the train/val noise split. A network trained well with noise may already capture part of this gain.
- Sources: https://www.isca-archive.org/interspeech_2019/qin19b_interspeech.pdf, https://arxiv.org/html/2404.14903v2, https://ar5iv.labs.arxiv.org/html/2007.08004

### Anti-takes: reorder the user's own recording and score against it

At enrolment, cut each take in time and swap the pieces to make 'wrong order' versions of the same voice and phrase. At run time add a penalty when the sound matches an anti-take as well as, or better than, the real takes.

- Size: 0 network parameters. 2 tunable constants (weight, margin), shared by all phrases. 3 anti-takes per take = 9 x about 0.45 KB = about 4 KB at 8 bits. They only need checking when the normal score is near the threshold, using a 3 s buffer of past embeddings (38 x 32 = 1.2 KB), so average compute is almost unchanged.
- Evidence: Kim et al. (query-by-example, 3 takes) split each take's waveform into 3 equal parts, shuffled them (5 orders per take) and used these as phrase-specific negatives to set the threshold. With 10 such negatives per query, both keywords landed at 0.050 false alarms/hour. With 100 general negatives they landed at 0.001 and 0.088. Missed wake-ups at 6 dB for 'Hey Snapdragon' were 3.95% versus 17.77%, though at different per-keyword false-alarm rates. They used the negatives for the threshold only; using them inside the score is my extension and is unproven. A second DTW paper also uses time-reversed segments as extra negatives, during training. In this project wrong word order fires 25.5% (33k) and 37.5% (11k) of the time, against 54% for plain MFCC matching, so there is a direct metric to move. Removing these also shows how much of the 'similar phrase' problem the network itself must learn.
- Risk: Helps word order only; it will not separate Hej Ola from Hej Ada. An offline trial could also use synthetic one-sound variants, but that is a separate idea. Validation swaps are simple joins of two words, so a rotated take resembles the test very closely and the gain may look better than for naturally spoken swapped phrases; trust the synthetic swapped family more than near_real. For very short phrases the 760 ms window blurs order, so dp and da may be nearly equal and genuine noisy wake-ups could be penalised. If metric learning on swapped families already solves order, this becomes unnecessary, so re-test it on the new networks before keeping it.
- Sources: https://arxiv.org/pdf/1910.05171, https://arxiv.org/html/2510.15432v2


## fusion

The cheapest route is to give the network the MFCCs for free and train it only on what they miss. Your own numbers suggest the two are complementary. MFCC+DTW misses 1.0% quiet, 21.9% noisy and 84.8% for other speakers. The 4,464-parameter net misses 2.9 / 57.4 / 30.8.

Published fusion gains are real but modest: 6% relative when DTW and acoustic systems were fused, up to 30% with nine systems. I found no paper testing MFCC plus a sub-5k net, so both proposals are hypotheses.

A classic cascade saves compute, not size: a verifier adds parameters and can only reject. The useful second stage here is therefore almost parameter-free, reusing the DTW path to reject phrases with one bad stretch.

Run proposal 1's no-training check first, on the existing width-16 and width-32 checkpoints. I ran no experiments. data/lab did not exist when I looked, so lab.prepare() must finish first.

### Residual net: MFCC and a 2-4k network fused inside one DTW

Join free MFCCs, computed from the same mel input, to the network's 32 numbers at every step. Run one DTW on the joined vector. Train the network with the MFCC part already in the similarity, so it learns only what MFCC lacks (other speakers, similar sounds).

- Size: Student size is 5w^2+197w+32, plus 1 fusion weight. w=16: 4,465; w=12: 3,117; w=8: 1,929 (about the same number of bytes at 8-bit, before scale factors). The DCT is a fixed 13x32 table (416 bytes) or computed in code. Mean/std tables add 58 values each (32 net + 26 MFCC), 116 in total.
- Evidence: Project numbers (quiet/noisy/other speaker missed): MFCC 1.0/21.9/84.8; width 16 2.9/57.4/30.8; width 32 after longer training 2.4/29.5/23.5. MFCC is far better in noise than width 16, and the network is far better across speakers. Literature: BUT's fusion of 13 DTW and 13 acoustic-keyword systems raised evaluation MTWV from 0.3557 (DTW) and 0.3041 (acoustic) to 0.3776, only 6% above the better one; the authors call them complementary. In SWS 2013, fusing 9 systems gave MTWV 0.5231, 30% relative over the best single one, with most of the gain by 5 systems. On KWS-DailyTalk, thresholds tuned on validation left uncalibrated learned embeddings below hand-made cepstra at some noise levels (F 18.7 vs 26.8 at 6 dB), though better on average (27.9 vs 25.3). None of these tests a net this small.
- Risk: MFCC cost is speaker-dependent, so a large weight will raise misses for other speakers; the synthetic families mix voices and should push a down, possibly to near 0. Gain may shrink once the net is trained with metric learning rather than distilled. MFCC from mel32 differs from the log_mel used in the 1.0/21.9/84.8 baseline, so score a=1 alone first. Validation has 72 real speakers at most, so differences of a few points are noise.
- Sources: https://www.fit.vut.cz/research/group/speech/public/publi/2014/szoke_icassp2014_p7899.pdf, https://www.isca-archive.org/sltu_2014/anguera14_sltu.pdf, https://www.arxiv.org/pdf/2510.15432, /home/user/tiny-wake-up/experiments/README.md, /home/user/tiny-wake-up/experiments/student.py, /home/user/tiny-wake-up/experiments/lab.py

### Second look with about 8 numbers: score the worst part of the DTW path

Keep the tiny network's DTW as a loose first stage. For each candidate, reuse its path to measure how well each quarter of the phrase matched, by network and by MFCC, and how evenly it was paced. A single logistic formula, trained once on synthetic families and shared by all phrases, makes the final decision. No second network.

- Size: 8 to 9 extra numbers (8 weights + optional bias) on top of any network; no extra network pass.
- Evidence: DTW averages cost over the whole phrase, so one wrong sound in 'Hej Ola' is diluted by the parts that match; a worst-quarter score is not. The project shows this failure: width 64 fires on similar phrases 14% of the time with one real take, 23% after longer training. Two-stage designs are established: DKU's Auto-KWS system requires both an SDTW stage and an embedding stage to pass (score 0.611 vs baselines 0.859 and 1.695), but it uses large networks, includes speaker verification and gives no one-stage ablation. A learned 0.5M verifier in DS-KWS slightly lowered Hey-Snips recall at 1 false alarm/h (table: 98.97% to 98.93%; reading the undefined 'M0' row as stage 1 only is my inference). So a second stage is not automatically a win, which favours a nearly free one. BUT likewise fused time-aligned scores linearly with binary logistic regression. The worst-quarter feature is my own idea, not taken from a paper.
- Risk: Quarters are short: a 0.8 s phrase gives about 7 steps, so a quarter is under 2 steps and noisy; fall back to thirds or a softmax-weighted mean. The network sees 0.76 s per step, so a single wrong sound is smeared over most of the phrase; the MFCC quarters (80 ms) may do most of the work and can hurt other speakers. Noise bursts also look like one bad quarter. Weights learned on synthetic voices may not carry over to real ones. The harness sets an ideal threshold per phrase, so any benefit from f8 (easier threshold setting in real use) will not show up there.
- Sources: https://arxiv.org/pdf/2104.04993, https://arxiv.org/html/2510.10740v1, https://www.fit.vut.cz/research/group/speech/public/publi/2014/szoke_icassp2014_p7899.pdf, /home/user/tiny-wake-up/experiments/README.md, /home/user/tiny-wake-up/src/tinywake/match.py, /home/user/tiny-wake-up/experiments/lab.py


## qbe

I found no published enrol-by-voice system under 100k parameters that reaches good false-alarm rates. The best small one is DS-CNN-S (21k): 62.5-68.8% detection at 0.5 false alarms/h with 3 takes, against 82.6-87.2% for a 482k ResNet15. That suggests the current 11k-33k models are already competitive, though the test sets differ. Larger systems: Qualcomm CTC 211k; DONUT CTC 168k; LiCoNet 694k with 1.98% misses at 0.3 FA/h on internal data.

Two transferable gains cost no deployed parameters:
1. Training-only phoneme and speaker-adversarial heads cut LiCoNet misses from 9.75% to 5.36%.
2. Negatives made by shuffling the user's own takes. For one keyword this cut misses from 17.77% to 3.95%, by setting a better threshold per phrase.

Confusable synthetic training data gave only a modest gain elsewhere (11.3% relative on confusable groups), so it may not fix similar phrases alone.

Page figures came through an automated page reader; check key numbers before quoting. Neither proposal has been run.

### Throwaway phoneme and anti-speaker heads on the 4k/11k network

Keep the planned metric-learning loss. During training only, add (a) a phoneme CTC head and (b) a speaker classifier behind gradient reversal. Delete both before export.

- Size: Deployed: unchanged, 11,456 (width 32) or 4,464 (width 16), about 11 KB / 4.5 KB at 8 bits. Training only: roughly 2-3k for the phoneme head and 10-40k for the speaker head.
- Evidence: Wang et al. (Interspeech 2024), 3 enrolment takes, misses at 0.3 false alarms/h, LiCoNet encoder (694k): word loss only 9.75%; plus speaker reversal 7.49%; plus phoneme loss 5.36%. Average pooling and a SoftTriplet word loss then brought it to 1.98%. The reversal step alone cut Conformer misses from 8.26% to 4.88%. These target two of our weak spots: other speakers (23.5% missed at 11k) and similar phrases. DONUT (168k, CTC phonemes) also beat DTW on phoneme posteriors on confusing phrases, 7.8% vs 20.8% EER, but it replaced DTW with CTC scoring, so it only indirectly supports a phoneme loss with DTW kept.
- Risk: The published gains are on encoders 60 times larger; a 4-11k network may lack capacity for three goals. The shifted pass about doubles encoder cost per step, so there are fewer steps in 20 CPU-minutes. Synthetic speakers may teach invariance to synthesiser quirks instead of real voices. Reversal can destabilise training; drop it if supcon loss rises. The 0.3 and 0.1 weights are my starting guesses, not the paper's recipe.
- Sources: https://arxiv.org/html/2409.00099v2, https://ar5iv.labs.arxiv.org/html/1811.10736

### Shuffled copies of the user's takes as negatives and per-phrase threshold

At enrolment, cut each take into three parts and reorder them to create wrong-order negatives. Use them to set the threshold for that phrase and as live competitors: fire only when sound matches a real take better than any shuffled one. No training.

- Size: 0 extra weights. Storage: about 10 steps x 32 bytes = 320 bytes per 0.8 s template; 3 takes plus 15 shuffles is about 5.8 KB at 8 bits, or about 2.2 KB with 4 shuffles kept. DTW work rises with the number of templates.
- Evidence: Qualcomm's 211k system used exactly this split-and-shuffle (3 segments, 5 orders, 3 takes -> 15 negatives) to predict a threshold. With 100 stored general negatives, false alarms varied by phrase (0.001/h vs 0.088/h); with shuffled negatives both phrases landed at 0.050/h, and Hey Snapdragon misses at 6 dB fell from 17.77% to 3.95%. They used it for thresholds only; using the shuffles as live competitors is my extension. It targets our wrong-word-order triggers, 24.5-44.5% for the 4k-33k copies. It works with any encoder, including zero-parameter MFCC.
- Risk: Will not help with one-sound changes such as Hej Ola; that needs the trained loss. Shuffled sound also resembles the target, so the competitor may raise noisy misses; that is why m is swept. For very short phrases a third is only about 0.25 s, shorter than the network's 0.76 s window, so shuffles may embed too close to the original. Our score is distance, not CTC likelihood, so the published gain may not carry over; the paper tested only two English phrases.
- Sources: https://ar5iv.labs.arxiv.org/html/1910.05171, https://arxiv.org/html/2408.12481v2, https://arxiv.org/abs/2505.22995


## distill

Distillation helps small keyword models most when combined with a metric loss. In one paper, 10-shot accuracy at 1% false accepts was 33.6% for triplet, 47.9% for ArcFace, 74.4% for distillation only and 76.9% for both. Those students had about 480k parameters. A 17k-parameter wake-word front end gained only 8% (relative), against 30% at 64k, so expect less at 4-11k.

Copying Google speech_embedding is the wrong target for similar phrases: it fires on 79.5% of wrong-order phrases itself, and longer copying made similar-phrase errors worse. I propose first distilling only similarities, from our own larger metric-trained network (nearly free). If that gives a gain, try DistilHuBERT with a head trained on the phrase families. Whisper-tiny's encoder is about 7.6M parameters, but I found no evidence for tiny few-shot students, so I skip it. All CPU times are my estimates; nothing was run.

### Metric loss plus step-similarity distillation from our own wider network

Replace the cosine/PCA copy of Google with supervised contrastive loss plus a relational loss. The student matches the teacher's step-to-step cosine matrix, which is the matrix DTW uses. The teacher is width 128 trained on the phrase families, not raw speech_embedding. Output size becomes free, so also try 16 numbers instead of 32.

- Size: Student width 16, d=16: 4,192 parameters (about 4.2 kB at 8 bits). Width 32, d=32: 11,456 (about 11.5 kB). Teacher width 128: 107,168, training only.
- Evidence: RKD (1904.05068): a ResNet18-128 student reached Recall@1 82.5 on Cars196, against 68.8 with triplet alone and 77.2 for its teacher. Similarity-preserving KD (1907.09682): WRN-16-1 error fell from 8.74% to 7.52% using a teacher only 3.5x larger, so a modest teacher can be enough. Both are image results; transfer to speech is untested. Repo evidence: the Google teacher misses 15.7% for other speakers but fires on 79.5% of wrong-order phrases, and longer copying raised similar-phrase firing from 14% to 23% at width 64. A teacher trained on families should not pass that on. Matching similarities also avoids forcing 4k parameters to reproduce exact coordinates.
- Risk: The teacher sees the same data as the student, so it may add little beyond the contrastive loss; the a=b=0 control settles that. The teacher forward pass slows steps within a fixed time budget, so also compare at equal step count. 20 CPU-min may be too short for a good width-128 teacher. Loss weights are my starting guesses.
- Sources: https://ar5iv.labs.arxiv.org/html/1904.05068, https://ar5iv.labs.arxiv.org/html/1907.09682

### DistilHuBERT teacher with a phrase-trained head, distilled by similarity

Use a frozen self-supervised speech model plus a small head trained on the phrase families as teacher, then use the same similarity losses as proposal 1. Run it only if proposal 1 shows that similarity distillation helps.

- Size: Students unchanged: 4,192 or 11,456 parameters. Teacher used in training only: int8 ONNX file of 24-38 MB plus a head of about 50k parameters.
- Evidence: Gok et al. (2506.17686), a wav2vec2 layer-16 teacher reduced to 64 numbers: 10-shot GSC accuracy at 1% FAR was 33.6% triplet, 47.9% ArcFace, 74.4% distillation only, 76.9% both (student about 480k). EdgeSpot (2601.16316) uses the same recipe: 16.6k parameters gave 40.1% and 43.3k gave 57.1%, with an 83.0% teacher, so size still limits accuracy strongly; it has no no-distillation control. LiteFEW (2303.07592): false rejects at 0.2/h went from 5.39% to 4.95% with a 17k front end, 3.78% with 64k and 2.86% with 264k; the 64k front end trained from scratch got 8.49%. HuBERT trained only on English beat multilingual XLSR-53 on Xitsonga, Mandarin and French word discrimination (2210.16043), which suggests but does not show that Polish will work. SCORE (2403.06260) found HuBERT layer 12 still identifies speakers 64.8% of the time, so a head trained across voices is needed. DistilHuBERT is reported 75% smaller and 73% faster than HuBERT, and its model card says Apache-2.0.
- Risk: The teacher is English-only and transformer outputs use future context that a 0.8 s student cannot see; swapped-word variants may expose this. If so, use wav2vec2-style convolution features instead. The precompute uses a full experiment's budget before any training. Published gains come from larger students and millions of real clips, so the gain at 4k may be close to the 8% LiteFEW saw at 17k. Avoid the Polish VoxPopuli wav2vec2 as teacher: its licence is CC-BY-NC-4.0.
- Sources: https://arxiv.org/html/2506.17686v2, https://arxiv.org/pdf/2601.16316, https://arxiv.org/pdf/2303.07592v1, https://ar5iv.labs.arxiv.org/html/2210.16043, https://arxiv.org/pdf/2403.06260, https://arxiv.org/abs/2110.01900, https://huggingface.co/ntu-spml/distilhubert, https://huggingface.co/facebook/wav2vec2-base-10k-voxpopuli-ft-pl


## tts

Synthetic-only positives are the weak point. In Google's 320k "Hey/OK Google" work, false rejects were 46.5% with TTS only, 17.9% after adding real negatives, 9.8% after adding real positives from 100 speakers, and 7.6% with 500. Real speech used only as negatives also lets a network learn "synthetic = phrase". For open phrases, the number of distinct phrases or confusables matters far more than clips per phrase.

Proposal 1 adds real same-phrase positives, using about 2,000 speakers already on disk. Proposal 2 makes unlimited confusables by cutting and rejoining clips, with no extra TTS. Neither adds parameters. Test them at widths 32 and 16.

A gradient-reversal synthetic/real classifier is lower priority: it cut errors only about 6% on average with no real positives. None of the papers' models is as small as 11k parameters, so the transfer is untested. I trained nothing. Table numbers come from automated page extraction of the opened papers.

### Real positives in every batch (joined real words + real speech as its own anchor)

Today metric.py takes every positive from synthetic families; real speech appears only as negatives in the loss. Add real positive groups from two local sources, so being synthetic no longer predicts being a phrase.

- Size: No extra parameters. Run at width 32 (11,456 params, about 11.5 kB at 8 bits) and width 16 (4,464 params, about 4.5 kB). Compare with the same width and minutes on metric.py unchanged.
- Evidence: Hey/OK Google, 320k-parameter model, false rejects at 0.133 false accepts/hour (2407.18879): TTS only 46.47%; TTS + real negatives 17.94%; + 10 real speakers 14.94%; + 100 speakers (1k clips) 9.78%; + 500 speakers (5k clips) 7.63%; real only 3.17%; TTS + all real 2.46%. With 100 speakers fixed, going from 2 to 20 clips each only moved 10.99% to 9.47%, so speaker count matters more. Synthetic and real are easy to tell apart inside such a model: a small classifier on its hidden layers reached 98.1% (2408.10463). Synth4Kws (2407.16840) also gains from mixing: 50k real clips alone 11.73% EER, plus TTS 8.19%, versus 12.62% for TTS alone. Local fact: the 16 Speech Commands words used in neither validation nor the final test have 1,759-4,044 clips each from 2,561 speakers before exclusions. That gives 240 ordered word pairs, each with a real swapped-order negative, and no alignment is needed.
- Risk: Validation 'real' items are also joined Speech Commands words, so part of any gain may be matching that recording style. Confirm on family_noisy, the Polish set and, once at the end, the 'Ada' test. Only 16 real English words means the network could memorise them: keep the real share at or below about one third. The two views in step 5 share one speaker, so they teach noise and tempo robustness, not other-speaker matching. There are no real Polish cross-speaker positives here; an aligned Polish word corpus would be the next step. The papers used one fixed phrase or much larger models.
- Sources: https://arxiv.org/html/2407.18879v1, https://arxiv.org/html/2408.10463v1, https://arxiv.org/html/2407.16840v1

### Unlimited confusables by cut-and-join, with equally spliced positives

Replace the fixed 3 near-negatives per family with partial-match negatives made on the fly in log-mel space, and use most batch slots for distinct phrases instead of clips per phrase. Splice the positives too, so the join itself is not a clue.

- Size: No extra parameters. Run at width 32 (11,456) and width 16 (4,464). No extra TTS time; only array slicing.
- Evidence: GraphemeAug (2505.14814, 320k params) replaced 10% of negatives with systematic confusables: AUC on synthetic hard negatives rose from 96.9 to 98.8 (about 61% of the error removed), and on real confusables from 97.8 to 99.0. Ordinary negatives stayed at 99.61-99.63 versus 99.65. Raising unique confusables from 10 to 10,000 gave most of the gain (58%). Synth4Kws (2407.16840), TTS only: 500 phrases x 100 clips gave 34.4% EER; 38k x 100 gave 12.6%; 38k x 10 still gave 16.9%, far better than 1k x 100 at 30.2%. The local set has only 1,100 families (at most 4,400 sound sequences) x 9 clips, so it is on the poor side of that curve. LLM-Synth4KWS (2505.22995): putting confusables in the same batch half of the time cut confusable-group AUC error 11.3% and LibriPhrase hard error from 14.4 to 12.6. For audio enrolment, phoneme-level hard-negative learning moved LibriPhrase-hard AUC from 90.8 to 93.0 (2412.20805, a Whisper-tiny encoder).
- Risk: A tail or head can match by chance, or differ only in near-silence: reject splices whose foreign part is under 20 frames or under -25 dB. Proportional cut points may not land on the same sound in two clips, so a positive splice could lose or repeat a sound; use c only near 0.5 for positives, or drop them if real_clean worsens. Pushing hard on one-sound changes at 4-11k parameters may cost noise and other-speaker recall; GraphemeAug also warns that very close confusables can cause false rejects. Half-phrase splices train coarse differences, so 'Hej Ola' should benefit more than single-sound changes. The hinge uses fixed alignment while the detector uses DTW, which is more forgiving, so gains may shrink.
- Sources: https://arxiv.org/html/2505.14814v2, https://arxiv.org/html/2407.16840v1, https://arxiv.org/html/2505.22995v1, https://arxiv.org/html/2412.20805v1


## realdata

Best find: the Polish part of the Multilingual Spoken Words Corpus (MSWC), CC-BY 4.0, 2.65 GB, direct download without login. I checked its index: 454,523 clips, 14,519 words, 2,420 speakers. Clips are cut tightly at the word edges and padded with digital silence. Many people read the same sentences, so joining neighbouring words of one recording rebuilds real spoken phrases. By my count, 15,110 two-word phrases have at least 8 speakers, and 973 of those with at least 4 speakers also occur in swapped order. That gives real-voice families like the synthetic ones. "Hej" has 72 speakers; "Ada" and "Ola" are absent. For English, LibriSpeech (CC BY 4.0) is already on disk but needs word timings; the start of the 34.8 GB MSWC English archive also works. Rejected: MOCKS has no Polish and is a test set; search results describe Hey Snips as non-commercial and Qualcomm as research-only. Neither proposal adds parameters. Nothing was trained.

### Real Polish phrase families rebuilt from MSWC

Mix about 40% real multi-speaker phrase families into the synthetic batches of experiments/metric.py. Same network, same loss.

- Size: No change: 11,456 (width 32) first, then 4,464 (width 16). About 11.5 kB / 4.5 kB at 8 bits.
- Evidence: Speaker variety is what synthetic voices lack. Google's wake-word study (arXiv 2407.18879) mixed TTS with real positives: misses were 15.28% with 1 real speaker, 9.78% with 100 and 7.63% with 500. At a fixed 100 speakers, 20 times more utterances per speaker (200 to 4k range and up) helped more slowly. That is a fixed-phrase task, so the gain here is an expectation, not a result. My count from the Polish split and alignment files, using only phrases whose words are all available as clips: 237,100 two-word tokens; 18,012 distinct phrases with >=4 speakers, 15,110 with >=8, 11,498 with >=10; 8,582 three-word phrases with >=4 speakers. Of the 18,012, 16,083 have a one-word-changed sibling that also has >=4 speakers, and 973 exist in swapped order. 2,375 speakers are covered. On 15 decoded clips, the non-silent part matched the alignment length to about 0.02 s and sat centred at about 0.5 s, so cutting and rejoining is feasible; audible quality of the joins was not checked.
- Risk: Alignment errors: the MSWC paper's listening tests found 1-5% wrong clips among typical samples but 21-30% among outliers (Spanish, German), worst for short words. Drop clips far from their phrase average after a first training pass. Read sentences differ from spoken wake-ups. Phrases are often mid-sentence fragments with sounds blended across words. Speakers lean male (273k male vs 70k female clips), so balance by gender. Words under 3 letters are missing. Rejoined pairs may teach join artefacts. Ship attribution for CC-BY 4.0 and do not try to identify speakers.
- Sources: https://mlcommons.org/datasets/multilingual-spoken-words/, https://mswc.mlcommons-storage.org/splits/pl.tar.gz, https://mswc.mlcommons-storage.org/alignments/pl.tar.gz, https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/fe131d7f5a6b38b23cc967316c13dae2-Paper-round2.pdf, https://arxiv.org/html/2407.18879

### Many-word, one-clip-per-speaker pretraining on Polish and English

Replace copying the Google model as the first stage with metric learning on thousands of real single words, then finish on phrase families.

- Size: No change: 4,464 or 11,456. The training loss adds nothing to the shipped model.
- Evidence: Published few-shot spotting on MSWC shows small encoders learn from this data, but also how much size matters. In arXiv 2306.02161, trained on 500 English MSWC words and tested on unseen Speech Commands words with 10 examples at 5% false accepts, triplet loss gave 76% accuracy with 407k parameters and 56% with 22k. Expect a modest result below 12k. The Polish split alone offers 11,227 words with >=10 speakers and 13,985 with >=5, so far more classes are available than the 500 used there. English is cheap to sample: the 34.8 GB archive supports range requests and is grouped by word in non-alphabetical order; the first 20 MB held all or part of 11 words (anatomy, kristen, kerosene, canada...).
- Risk: Single words may not carry over to phrases or to word-order errors; the second stage must fix those. A 4k-11k network may simply be too small, as the 407k vs 22k gap suggests. The first part of the English archive is an arbitrary, not guaranteed random, sample of words. Same alignment noise and gender imbalance as proposal 1. Mostly read speech from close microphones, so echo and noise augmentation remains necessary.
- Sources: https://ar5iv.labs.arxiv.org/html/2306.02161, https://mlcommons.org/datasets/multilingual-spoken-words/, https://mswc.mlcommons-storage.org/audio/en.tar.gz, https://www.openslr.org/12/, https://huggingface.co/datasets/voiceintelligenceresearch/MOCKS/raw/main/README.md


## classic

The strongest classic lesson: keep DTW and learn only the frame distance. Grangier & Bengio (2007) kept template DTW and raised keyword AUC from 59.6% (Euclidean on MFCC) to 93.8% by training a small shared frame encoder with a ranking loss. That beat an HMM with a garbage model (87.9%). Hunt's older IMELDA work found a purely linear transform beat cepstra in clean, noisy and tilted speech (search abstract only).

Proposal 1 is a linear, roughly 700-parameter frame encoder with noise-adaptive compression instead of log. Proposal 2 has no network: a 64-entry sound codebook turns distance into "closer to the take than to ordinary speech", plus a worst-segment penalty aimed at Hej Ola and swapped words. The two can be stacked for about 2.3 KB. Not worth testing: LPC front ends (no evidence found) and per-phrase z-norm or m-norm (redundant, because the bench already sets a threshold per user). No experiments were run.

### Learned linear frame distance: PCEN + rank-12 filters + DTW (IMELDA / siamese-DTW, about 700 parameters)

Replace the conv network with one adaptive compression step and one separable linear projection that sees only about 130 ms. Emit a vector every 40 ms instead of 80 ms, and let DTW handle all long-range context. No hidden layers and no batch norm.

- Size: About 700 (700 bytes at 8 bits): 32x12 frequency matrix = 384, 12 channels x 2 temporal filters x 13 taps = 312, plus 3 PCEN scalars. Ladder to try: rank 8 = 467, rank 12 = 699, rank 16 = 931.
- Evidence: Grangier & Bengio 2007 (opened): on 30 keywords, same templates and DTW, average AUC was 59.6% for Euclidean MFCC, 87.9% for an HMM with a garbage model, and 93.8% for a learned shared frame encoder trained with a DTW ranking loss. Their encoder was a one-hidden-layer MLP, so the linear version is my reduction. Hunt & Lefebvre 1989 (search abstract only, paper not opened) report that linear discriminants of filter-bank outputs (IMELDA) beat all other representations in clean, noisy and tilted speech. For noise, PCEN (opened) cut false rejects by about 14 points absolute against log-mel with multi-loudness training on a far-field car set. Kim & Stern 2009 (opened) report a 12-13 dB SNR gain over MFCC in white noise and 8 and 3.5 dB in two other conditions. The present 0-parameter matcher already scores 1.0% clean, so the target is its 21.9% noisy and 84.8% other-speaker misses.
- Risk: A linear map may not remove vocal-tract differences, so other-speaker misses may stay far above the 23-25% of the conv models. That would show where nonlinearity becomes necessary. Training voices are synthetic. PCEN in clips that start with near-silence can overshoot at onset, unlike in continuous speech. The 40 ms hop makes DTW about 4 times costlier per second than the 80 ms hop, though still tiny.
- Sources: https://www.isca-archive.org/interspeech_2007/grangier07_interspeech.pdf, https://arxiv.org/pdf/1607.05666, https://www.cs.cmu.edu/~chanwook/MyPapers/PNCC_INTERSPEECH_ver03.pdf, https://www.isca-archive.org/interspeech_2004/matton04_interspeech.html (abstract page: jointly trained discriminative frame distance; claims to beat comparable HMMs, no numbers), https://dblp.dagstuhl.de/rec/conf/icassp/HuntL89.html (seen in search results only, NOT opened)

### Background-relative DTW: 64-sound codebook as filler model, plus worst-segment score

Change only the matcher. Score each step by how much closer the live sound is to the take than to the nearest ordinary speech sound. Weight distinctive take frames more. Add a penalty for the worst quarter of the phrase, so one wrong word cannot be averaged away. It works on plain MFCC or on any embedding, including Proposal 1.

- Size: 0 network weights. Codebook of 64 x 13 = 832 bytes for MFCC, or 64 x 24 = 1,536 bytes on Proposal 1. Three global constants. Nothing is trained on the user's phrase.
- Evidence: Grangier & Bengio's HMM baseline includes a phone-loop garbage model and reached 87.9% AUC against 59.6% for plain template matching. That comparison also changes the acoustic model, so it is only indirect support. Zhang & Glass 2009 (opened) used an unsupervised 50-component GMM as the whole acoustic model for DTW keyword search. They found too few components hurt badly and chose 50, close to the number of phones; with 5 examples they report P@N 33.0% and EER 16.8% on lectures. This supports about 64 codes. Szoke 2014 (opened) shows raw DTW scores are badly calibrated: MTWV rose from 0.000 to 0.173 with m-norm. That is per-query normalisation, which this bench's per-user threshold already covers, so the gain here must come from normalising each moment. The worst-segment score is my own hypothesis, aimed at the 54% wrong-word-order firing rate of plain matching.
- Risk: Subtracting b[t] can amplify noise frames that lie far from all codes; the noisy half of the codebook and lam < 1 limit this. The worst-segment term may raise noisy misses when one burst masks a quarter of the phrase, trading misses for fewer similar-phrase triggers. On MFCC it will not fix the 84.8% other-speaker misses, because the features themselves carry the voice. No opened source tests this exact per-moment normalisation.
- Sources: https://sls.csail.mit.edu/archives/root/publications/2009/ASRU09_Zhang.pdf, https://www.fit.vut.cz/research/group/speech/public/publi/2014/szoke_icassp2014_p7899.pdf, https://www.isca-archive.org/interspeech_2007/grangier07_interspeech.pdf


## hash

Nothing was trained. Best bet under 2 kB is a closed-form LDA on computed (0-byte) time-frequency DCT features, learnt from aligned same-phrase clips by different voices: 1,584 bytes, a few CPU-minutes. The second is a trained network whose large 1x1 mixing matrices are random -1/0/+1 values regenerated from a seed: 1,888 bytes. Evidence is against fully random encoders: an echo-state speech encoder went from 6.8% to 32.2% word errors, while random mixing between trained filters lost almost nothing. So I reject pure reservoirs. The LogNNet reservoir keyword paper reports 92.04% on only 4 words with a classifier trained on them, so it doesn't show training-free enrolment. Hashing networks were not researched. Expect the biggest gain on other speakers (now 84.8% missed at zero parameters), less on noise. I expect neither to beat 11k parameters overall. LDA evidence is mixed: it helped word accuracy in one paper but not same-different scores in another.

### LDA-1.6k: computed 2-D DCT + one closed-form cross-voice projection

Replace the network with fixed, computed features (cepstrum x slow time-DCT over 310 ms) followed by one 65x24 matrix solved by generalised eigen-decomposition. Same-phrase clips by different voices, clean and noisy, define what to ignore. Keep DTW. No gradient training.

- Size: 65x24 matrix + 24 offsets = 1,584 values = 1,584 bytes at 8 bits (about 800 at 4 bits; 16 outputs = 1,056 bytes). DCT tables are computed. A few scale constants are extra.
- Evidence: (1) van Vuuren & Hermansky 1997, connected digits, word accuracy: plain features 83.7, RASTA 88.0, first LDA time filter 91.8, three LDA filters 94.6 versus 90.0 for plain+delta+double-delta. (2) Jansen et al. 2013, cross-condition word matching with DTW on Switchboard, average precision: MFCC 0.191, PLP 0.177, PLP cut to few coefficients 0.212, FDLP 0.215, FDLP cut to 5 coefficients 0.257. So dropping speaker detail helps even at zero bytes. (3) Learning from aligned same-word pairs works, though shown with neural nets rather than LDA: Last et al. 2020 raise average precision from 35.9 (MFCC) to 45.5 with true word pairs. (4) Counter-evidence: Liu et al. 2017 found LDA on MFCC, with unsupervised labels, did not help same-different matching (0.247 to 0.251 dev, 0.224 to 0.219 eval). Our labels are true phrase identities, which is the bet. (5) PCEN with 4 fixed numbers cut missed wake-ups by about 14 points absolute versus log-mel at 0.1 false alarms/hour, on a far-field car set with a trained CNN.
- Risk: A linear map cannot undo vocal-tract differences or additive noise fully, so other-speaker misses may stay well above the 11k network. Synthetic voices may understate real within-class variation. The Sb2 term may amplify alignment errors rather than the changed sound. PCEN gains were shown with a trained CNN and far-field car audio, not DTW. The 40 ms hop also changes timing resolution, so report one LDA run at hop 8 for a fair comparison.
- Sources: https://speech.ee.ntu.edu.tw/previous_version/vanvuuren_euro97_1.pdf, https://cs.utexas.edu/~harwath/papers/ICASSP2013_JHU_Workshop.pdf, https://arxiv.org/pdf/2003.12799, https://arxiv.org/pdf/1702.01360, https://arxiv.org/pdf/1607.05666

### Seeded-mix-1.9k: random ternary mixing from a seed, trained time filters only

In the depthwise-separable network, make all 1x1 mixing matrices constant random {-1,0,+1} values regenerated from a stored seed. Store and train only depthwise filters, per-channel scales/offsets and the output layer. Train with the existing metric-learning loss.

- Size: Width 48: stem scale+offset 96; 3 blocks x (48x5 depthwise + 96 scale/offset) = 1,008; output 48x16+16 = 784. Total 1,888 values = 1,888 bytes at 8 bits, plus a 4-byte seed.
- Evidence: Mordido et al. 2021 did this on Speech Commands v1. MatchboxNet-3x1x64 went from 77k to 60k parameters with accuracy 97.21 to 97.07; at equal size (77k) the random-mix network was better, 97.41 versus 97.21. In a width-w block, trained mixing costs w*w, so at width 48 it would add 2,304 per block; the seed removes that. Boundary from Echo State Speech Recognition (LibriSpeech test-clean): a fully random encoder raised word errors from 6.8 to 32.2 (512-size model). In its layer ablation, two random encoder layers gave 34.5, one gave 8.9 and none 6.3. So some trained layers must stay, which is why the time filters are trained here.
- Risk: Published results are at 60k+ parameters on closed-set commands; nothing found shows it works at 2k or for unseen phrases. The hidden mixing is random, so width 48 may give less useful capacity than 16 trained channels. It saves storage, not computation: roughly 6x the operations of the width-16 control in each mixing layer (half of them zero, the rest additions). The training loss may overfit synthetic voices. Matrix-seed luck can look like progress, so confirm on several seeds.
- Sources: https://arxiv.org/pdf/2103.17142, https://arxiv.org/pdf/2102.09114, https://arxiv.org/pdf/2509.00862
