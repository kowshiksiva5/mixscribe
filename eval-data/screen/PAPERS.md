# What others proved, and what we copy (26 Dec 2026)

His word, 10:17: learn from research and replicate, no methods of our own where a published one exists. "Checked" = I read the number in the paper; the rest is a helper's reading.

## People talking at once
- **Teach the recogniser on separated voices.** [2309.08454](https://arxiv.org/html/2309.08454v2), LibriCSS: 7.9 -> 7.2 behind a strong separator, 21.6 -> 19.9 behind a weak one; one epoch, longer did not help. Checked (table 2).
  We already do this with real calls: the 5.5 h of round 1 hold MossFormer2's voices wherever two talk (pairs.py).
- **Made-up overlaps first, real calls second.** [2605.15442](https://arxiv.org/html/2605.15442v1), average of several sets: real only 10.9, made-up only 10.0, both together 8.8, made-up then real 8.7. Clips from many sources beat clips from
  one, even a matching one; more overlap than natural helps the recogniser. **We do not do this yet: the biggest gap.** Checked (table 3): much of that average comes from made-up test sets; on real
  meetings it is 17.7 -> 16.3 (NOTSOFAR) and 15.5 -> 14.9 (AMI), 4 to 8% fewer errors. Shown with a one-stream model told who talks (DiCoW), not behind a separator.
- Real talk in training gave the winner of NOTSOFAR most: 16.6 -> 12.1 -> 9.9 (several microphones) ([2409.02041](https://arxiv.org/html/2409.02041v2)).
- Some of the raw sound mixed back into the separated voice: 10.63 -> 10.09, votes of several systems -> 9.48 (MISP 2025 winner, Mandarin, [2505.22013](https://arxiv.org/html/2505.22013v1)). A fixed mix by loudness was worse than none.
- Telling the recogniser who talks when (DiCoW, SE-DiCoW, [2601.19194](https://arxiv.org/html/2601.19194v1)): large gains, but batch 96, 40,000 steps, never shown for a Canary model: later, if at all.
- Does not help: splitting before a recogniser that already knows the place (more words lost, [2304.00871](https://arxiv.org/html/2304.00871)); read speech alone as raw material.

## Training a big recogniser on a few hours
- **Our strength setting is one that causes loops.** [2606.07608](https://arxiv.org/html/2606.07608) (Whisper, Swiss German): alpha twice the rank, which is what we use, gave one good pass and then repeats and invented words; alpha a fifth of the
  rank removed them, 27.50 -> 26.28. Checked (5.2.1). That run also had a larger rank (160) and batch (256), so not all of it is the strength.
- **Training only the attention layers does not teach a model to stop.** [2609.32560](https://arxiv.org/html/2609.32560) (66 Whisper runs): with the two feed-forward layers added, fewer words written on sound without speech in 15 of 15 pairs. Checked. We train
  attention only.
- Other people's talk: keep it to 10 to 30% of what the model sees, by weight, not all of it at its natural size ([NVIDIA, Saudi Arabic](https://developer.nvidia.com/blog/fine-tuning-nvidia-nemotron-for-saudi-arabic-dialects-with-a-path-to-other-languages/); Parakeet Hebrew-English
  70/20/10). Fits our own result: 28.6 h of other talk alone made calls worse (44.3 -> 45.1).
- Joining several trained copies: 1 h of data 21.2 -> 19.0, 10 h 18.5 -> 17.1 ([2505.20477](https://arxiv.org/html/2505.20477)); points of one run gave nothing.
- A smaller step size forgets less: lr 1e-4 against 1e-5 on 6.3 h, own test 3.31 / 3.16, talk it never saw 14.12 / 11.77 from 9.09 ([2611.41510](https://arxiv.org/html/2611.41510)).
- Joining short clips to longer ones, half of the time: 7.4 / 20.0 -> 6.4 / 19.2 (Interspeech 2022, damania22; helper's reading).

## Machine-made labels, votes, decoding (helper's reading, not checked by me yet)
- **Labels two different readers agree on:** 100 h kept where three models differ by under 5% of letters did as well as all 7,500 h, 12.2 / 12.3, random 100 h 13.3 ([2506.03681](https://arxiv.org/abs/2506.03681)); Hindi calls, 50 h by hand + 550 h by
  machine, under 20% apart: 2 to 4 points ([2606.18659](https://arxiv.org/abs/2606.18659)); learning from the OTHER model's labels beats one's own, 33.65 against 34.96 from 36.11 ([2609.30469](https://arxiv.org/abs/2609.30469)). One round is enough.
- **A speech language model as decider** over three readers: 12.04 -> 9.85, plain voting 12.92, worse than the best reader ([2506.11089](https://arxiv.org/abs/2506.11089)). We do NOT have this step (corrected 26 Dec 11:32 from the code: Nemotron 30B hears the sound but never sees the other readings, and pipeline votes). Deciders without the sound broke 13 to 32% of right
  lines, with it 1 to 3% ([2610.30385](https://arxiv.org/abs/2610.30385)).
- Beam of 5 in place of greedy: 11.0 -> 10.6 on Whisper, silence cut out first 10.6 -> 10.2 ([2212.04356](https://arxiv.org/abs/2212.04356)). Never measured on a Canary model: cheap to try.
- Does not help: text-only correctors on one reader, plain votes with a weak reader, overlapping windows glued together (10.4 -> 11.7).

Checked by me since: 2506.03681 (12.3 all, 13.3 random, 12.2 kept) and 2506.11089 (12.04 best reader, 12.92 votes, 9.85 with sound). 2609.30469 and 2606.18659 not opened by me.

## How the best Hindi and Telugu readers were made
- The closed leaders (chariot-1, akshara, kapture) and Trelis tara publish no recipe. The open ones say: **the labels matter most.**
- **Zencastr Hindi** ([card](https://huggingface.co/zencastr/nemotron-3.5-asr-streaming-0.6b-hindi)): 32,843 h of podcasts without text; a line written by the student is kept only where the Bodhan model agrees; six rounds, all weights:
  conversation 27.2 -> 20.3, Vaani 20.2 -> 18.6. Checked.
- Strict choice of labels cut errors 10 to 39% at the same 1,000 h, most in Telugu ([2610.26776](https://arxiv.org/html/2610.26776v1); helper's reading).
- Made-up voices add little for free talk: Telugu 54.3 -> 53.6 ([2606.17662](https://arxiv.org/pdf/2606.17662); helper's reading).

## The order we copy them in
1. Gentle strength, feed-forward layers, one fifth other talk (recipe.py; on Colab since 26 Dec, ~11:00).
2. Made-up overlaps from public talk, split by our own splitter, before the real calls (mixes.py).
3. Public talk without text, or badly written: keep only what two different readers agree on, one round.
4. Joining copies trained with different settings; five beams instead of one.
