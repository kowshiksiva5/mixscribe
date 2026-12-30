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

## Read on 28 Dec 2026 (helpers read the papers; the numbers are theirs unless marked)
- **Bodhan's own fine-tuning guide** ([AI4Bharat/indic-transcribe-flex-finetune](https://github.com/AI4Bharat/indic-transcribe-flex-finetune), read by me): no setting in it is measured as a gain; training all weights on 38 h of one language made that language 1.8 points worse; the encoder's running averages
  must stay still (we do that); small adapters at 5e-5 changed nothing in 400 steps. Our recipe gains more than anything they report.
- **Talk of the same kind beats much ordinary talk.** [2603.06373](https://arxiv.org/abs/2603.06373) (Hindi-English doctor talk): 1,800 h of public Hindi 27.7 -> 26.0, then about 21.5 h of the same kind 25.7 -> 19.6.
- **Labels two readers agree on, Hindi calls.** [2606.18659](https://arxiv.org/abs/2606.18659): 50 h by hand, then + 550 h by machine (kept under 20 % apart): 23.3 -> 19.7 (NeMo), 19.0 -> 16.6 (their own).
- **Training on the measure itself.** Attention models: [1712.01818](https://arxiv.org/abs/1712.01818), about 8 % fewer errors (from memory, not opened again). Speech language models: [2509.01939](https://arxiv.org/abs/2509.01939), meetings after ordinary training 19.2 -> 15.6 near, 44.3 -> 32.0 far; [2610.32572](https://arxiv.org/abs/2610.32572): helps with
  machine labels (17.2 -> 12.2), not with labels by hand (10.3 -> 10.8). Neither is our kind of model.
- **Rooms, voices, noise, telephone sound** on half of the clips: [Kapture](https://huggingface.co/blog/kapturecx/solving-the-data-problem-for-indic-a-technical-rep) (22 Dec 2026; no measured share of the gain); rooms and noises: [OpenSLR 28](https://www.openslr.org/28/).

## Open parts looked at for every piece of mixscribe (28 Dec 2026, evening)
Three helpers searched; "card read" = I opened the model card or repo myself. Numbers are the makers' own unless "ours".

| Part | We have | Best found outside | Taken? |
|---|---|---|---|
| Names and jargon | nothing in the normal way (`--terms` only reached the 30B model) | word list as a tree in the beam search, [whisper-ctc-trie-biasing](https://github.com/hannan72/whisper-ctc-trie-biasing) (MIT, card read): listed words wrong 7.88 -> 3.18 % on LibriSpeech, other words not worse; the same list as a prompt made it worse | **the method, yes** (`bodhan_mlx.Names`). Ours, 28 tuning calls, lists of 100 names: Telugu names right 212 -> 273 of 334, Hindi 24 -> 27 of 64 |
| Which language is it | Whisper large-v3 | the same in turbo, half the size | no, ours: Telugu heard first in 0 of 14 Telugu calls (large-v3: 14 of 14); a Kannada sample no longer noticed |
| | | [indic-spoken-lid-small](https://huggingface.co/altslate/indic-spoken-lid-small) (Apache-2.0, 23 MB, card read), Anuvani-LID (169 MB) | not tried: it runs beside other steps now, so nothing is won by a faster one |
| Reader, Hindi | our trained Bodhan Core | [Zencastr Nemotron](https://huggingface.co/zencastr/nemotron-3.5-asr-streaming-0.6b-hindi) (Indic Open Model licence, card read): taught by the very model ours is made from; does not say in which letters English comes | no |
| Reader, Telugu | our trained Bodhan Flex | [Shruti Telugu](https://huggingface.co/udgamlabs/shruti-telugu) (Apache-2.0, 30 MB, card read): 45.4 % wrong on 200 DiarBench clips, writes 53.7 % of the English words in English | no: for a phone it is the one to take |
| Faster writing | our own beam search, no copies since tonight | [flex-fast](https://huggingface.co/Aslamsdm/indic-transcribe-flex-fast) (a day old, Malayalam only, compared only with its teacher) | no |
| Who talks when | Nemotron-3-Diarization | DiariZen Large (weights non-commercial), pyannote community-1 (worse) | no |
| Two at once | MossFormer2 | TF-Locoformer (heavier, licence not checked), [SE-DiCoW](https://huggingface.co/BUT-FIT/SE-DiCoW) (Apache-2.0, no Hindi or Telugu numbers) | no |
| Times of words | SraVaani | Omnilingual CTC 300M, [FuseAlign](https://huggingface.co/Zyphra/fusealign) (both Apache-2.0) | no: SraVaani is needed for the language changes anyway |
| Sounds | BEATs | EfficientSED fmn10 (MIT): lighter, a little less exact | no |
| Feelings | WavLM large | nothing lighter with proof | no; ours in half precision instead |
| Noise | none before the reader | papers agree: a filter before the reader mostly hurts | nothing to add |

Tried and out: closing gaps of one voice up to 1 s instead of 0.6 (helps who-talks-when in [2610.20327](https://arxiv.org/abs/2610.20327)). Our 28 tuning calls, words wrong by speaker: Telugu 37.34 -> 37.45, Hindi 21.84 -> 22.19. 0.6 stays.
Not for us: raw sound mixed back in by confidence ([2602.20967](https://arxiv.org/abs/2602.20967)). Read in full 29 Dec: noise with one talker, no talk at once, and every clip is read twice.

Tried and out, 29 Dec: a second Telugu reader beside the first (37.21 -> 36.99, rule 0.3; twice the reading time); 1.0 s instead of 1.5 around an overlap (Telugu 37.15, Hindi 21.94 -> 22.13).

## One model or a chain of parts, and hearing people who talk at once (30 Dec 2026)
Read by me: the abstracts of all, and the parts with the numbers quoted here. None of these papers tests Telugu.

| Paper | What they found | For us |
|---|---|---|
| [2603.22709](https://arxiv.org/abs/2603.22709), three English sets | one-model systems keep up with two people, get worse with more people and more overlap; chains of parts hold | keep the chain |
| [2610.08063](https://arxiv.org/abs/2610.08063), NTT, MLC-SLM challenge | chain (who talks, then a trained Qwen3-ASR) more reliable than a trained VibeVoice; best chain 15.28 on the development set | the same |
| [2610.25824](https://arxiv.org/abs/2610.25824) MS-Bench | in overlap 71 to 93 % of the talk is noticed, only 31 to 63 % is put under the right person | overlap is the open problem for everybody |
| [2604.22467](https://arxiv.org/abs/2604.22467) DM-ASR | a small reader (0.6B) that hears the mixed room and is TOLD who talks when: 18.5 against 32.3 for a chain that cuts the sound (AMI, close microphones). Theirs was trained on 630 h of such talk, the chain was not | **the direction that fits us** |
| [2611.10659](https://arxiv.org/abs/2611.10659) Pandemonium (weights CC-BY-4.0, English) | the same idea on Parakeet, everybody read together, marks repaired on the way: 16.3 -> 14.7 with true marks, 20.0 -> 19.2 with found ones; 4,000 h made up + 4,600 h machine-labelled + 115 h real | the same direction; needs far more training than a free card gives |
| [2611.16371](https://arxiv.org/abs/2611.16371) SSC | only 1.46M new weights tell Qwen3-ASR 0.6B who talks: 6 % fewer errors than the older way of telling it; eight graphics cards, 15,000 steps | the light form of it |
| [2609.30476](https://arxiv.org/abs/2609.30476) | strength of "listen to this person" set per clip while writing: up to 5.6 % fewer errors than the same model without | only for a model trained this way |
| [2505.22013](https://arxiv.org/abs/2505.22013) MISP 2025 | room sound mixed back into the split voice; the share chosen per clip by a small trained helper | tried without the helper, see LOG.md |
| [2609.24199](https://arxiv.org/abs/2609.24199) Vimarsha, [2603.00941](https://arxiv.org/abs/2603.00941) OIWER | usual scores count allowed Indian spellings as mistakes; with them allowed the average falls from 18.1 to 11.5 (OIWER) | our Telugu score holds many of these |
| [Moshi 600M blog](https://huggingface.co/blog/edwixx/shrinking-full-duplex-speech-training-a-600m-moshi) | English model that listens and talks back; does not write down the talk; no weights | no |
| [whisper.blood](https://github.com/Heman10x-NGU/whisper.blood) | Whisper base.en and small.en very fast; English only | its speed trick (many pieces on one read of the weights) is already in ours |
