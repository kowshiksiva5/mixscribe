# mixscribe in detail

The [README](../README.md) has the short version. This page holds every step, every number and every known limit.
Commit ids here and in the experiment log are from the private working copy this repository is published from.

## Two ways to read

| | Person by person | The whole room (`--full`) |
|---|---|---|
| When | Hindi, Telugu and English talk: the normal way since 30 Dec 2026 also without [our trained files](#our-own-training) | `--full`, or any other language |
| Who writes | Bodhan, one reading | a vote of Nemotron 30B, Bodhan and SraVaani |
| Memory at peak | 5 to 8.5 GB | 26 to 28.5 GB |
| Words wrong by speaker, 15 calls that chose nothing about this way of reading | **22.6 %** (Telugu 39.5, Hindi 16.0) | 29.8 % (Telugu 51.3, Hindi 21.3) |

**Person by person** (28 Dec 2026). Steps 1 to 3, the sounds and the feelings are the same as below. Then every person's talk is cut out of the
recording by the speaker marks; where two talk at once, the clip comes from the voice splitter. SraVaani reads each clip for word times
and changes of language, Bodhan (with our training, where the files are in place) reads each clip once,
weighing five possible texts side by side, and writes the text. The words go back to their place in time, turn by turn.
What Bodhan wrote three times in a row it cannot write once more: people's own tracks hold much hesitation, and it could repeat a dot or a
word without end. If a track cannot be read, the draft of the whole room (step 4) is the result, still without the 30B model.

On the two read-speech test files that mix the three languages (used for tuning; word error Hindi-Eng / Telugu-Eng / all), light mode with our training -> person
by person: clean 9.7 / 22.5 / 14.8 -> 8.3 / 20.7 / 13.2, noisy 15.9 / 28.7 / 21.0 -> 12.6 / 26.7 / 18.2. 25 minutes took 170 and 177 seconds and 8 GB. The same day Bodhan and the feelings model moved from torch
to MLX: 65 and 84 seconds, 6.6 GB, word error 8.3 / 20.6 / 13.1 and 12.6 / 26.5 / 18.1. Torch builds a new program for the graphics chip for every new length of clip, MLX does not.

Evening of 28 Dec, old and new one after the other on a busy Mac, the text as good as before (at most 0.1 apart on the read-speech files):

| Recording | Before | Now | Memory before | Memory now |
|---|---|---|---|---|
| 73 seconds, a call | 19 s | 15 s | 5.7 GB | 4.5 GB |
| 25 minutes, clean | 83 s | 58 s | 7.4 GB | 7.1 GB |
| 25 minutes, noisy | 94 s | 65 s | 6.6 GB | 7.5 GB |
| 32 minutes, a meeting with 10 minutes of talk at once | 255 s | 177 s | 6.6 GB | 7.7 GB |

Morning of 29 Dec, again old and new on a busy Mac:

| Recording | Before | Now | Memory before | Memory now | Word error before | now |
|---|---|---|---|---|---|---|
| 67 seconds, a call | 33 s | 16 to 18 s | 5.3 GB | 6.5 GB | | |
| 25 minutes, clean | 65 s | 34 s | 7.4 GB | 7.9 GB | 13.2 | 13.1 |
| 25 minutes, noisy | 76 s | 52 s | 7.5 GB | 8.0 GB | 18.1 | 17.9 |
| 32 minutes, a meeting with 10 minutes of talk at once | 161 s | 102 s | 7.8 GB | 8.3 GB | | |

Afternoon of 30 Dec, old and new in turns, the Mac far busier than on both days before (load 20 to 95): Bodhan no longer copies its memory of written words each time a clip ends; SraVaani and the
sounds start sooner; after `mixscribe setup --neural` most of the feelings are judged on the Neural Engine while Bodhan writes.

| Recording | Before | Now | Memory before | Memory now | Words |
|---|---|---|---|---|---|
| 10 minutes, a Hindi call | 43 s | 43 s | 7.3 GB | 7.0 GB | 1,614 of 1,614 the same |
| 16 minutes, a Telugu call | 50 s | 47 s | 7.4 GB | 6.9 GB | 2,518 of 2,518 the same |
| 25 minutes, clean | 45 s | 39 s | 7.3 GB | 7.4 GB | 2,593 of 2,596 the same; word error 18.5 and 18.5 |
| 25 minutes, noisy | 60 s | 53 s | 7.4 GB | 7.6 GB | a few differ, in the mumble behind the talk; word error 23.3 and 23.0 |
| 32 minutes, a meeting | 72 s | 67 s | 7.6 GB | 7.5 GB | 4,916 of 4,916 the same |

On the 28 tuning calls named below, words wrong by speaker went on 29 Dec from 37.34 to 37.21 (Telugu) and from 21.84 to 21.94 (Hindi), and with the faster writing of 30 Dec to 37.25 and 21.97: no change that means anything. What saves the time: every engine loads while
the one before it is at work (`child.Helper`); SraVaani's writing half and the sounds model run without torch, many clips side by side; Bodhan's trained files are read in 0.4 s
instead of 4; Core names a clip's language from 8 seconds of it; the splitter works in half precision with its attention weights computed once.

The 15 calls are tuning recordings of Indic DiarBench, each read by a trained copy that never heard it; the rule for passing was fixed
before the first score. The change is -7.2 points (95 % interval -11.2 to -3.7), better in 13 of 15. The same 15 calls had helped to choose the training recipe,
which both columns use. It was not measured on held-out calls: all looks at those are used up.

Two steps came after that check: five texts side by side for both languages, and for Telugu the average of three trained copies in one file. They were chosen on the
other 28 tuning calls (14 each), read by copies that never heard them: words wrong by speaker, vote 46.1 / 28.3 (Telugu / Hindi), the version of the
check 38.5 / 22.5, now 37.4 / 21.8. No unused recordings were left to confirm these two steps. On the read-speech files they changed nothing for sure
(+0.3 points, 95 % interval -0.2 to +0.8): numbers come out as words a little more often, which counts as an error there.

## Every step of the whole room

1. **Audio**: any format ffmpeg reads; quiet recordings are lifted to a working level (a file 35 dB down scored as
   well as the normal one). In a noisy room (speech less than 20 dB over the noise floor) a filtered copy
   (MossFormer2 SE 48K) feeds SraVaani and the third decode; the first two decodes stay on the plain audio.
2. **Speakers**: a speaker model marks who talks when; speech without words around it is how the tool finds
   dropped stretches.
3. **Language**: with the models of `mixscribe setup --full`, Whisper large-v3's detector listens to six stretches of talk, and a clearly heard language
   other than the Indian ones and English changes the plan. Without them Hindi, Telugu and English are expected; Bodhan Core tells them apart clip by clip and
   says so when most of the talk is in another Indian language. Talk from Europe it takes for English (made-up voices, 30 Dec 2026).
4. **Helpers, each in a process of its own that ends before the main model loads** (so memory never holds both):
   - SraVaani 1.5 (ARTPARK-IISc) writes Telugu with word times.
   - Bodhan Indic-Transcribe (Bodhan AI) writes Hindi (Core) and Telugu (Flex); the model that does not write a window reads it
     too and votes. It has no word times and takes them from
     the other engines. It is left out of talk that is only English, which it would write in Indian letters. It writes one
     language per window: with both Hindi and Telugu it runs after SraVaani and its windows end where the talk changes
     between them. Its own language check overrules SraVaani's where it is at least 98% sure.
   - BEATs, trained on AudioSet's strong labels (PretrainedSED), finds sounds that are not words. Of what it reports, about
     one in five is wrong, and quiet sounds such as a sniff or a gasp are mostly missed. A laugh or a cough is given to the
     speaker whose voice is heard in it, else to nobody.
   - **Two people at once.** Every engine writes one voice at a time and drops the other. Where the speaker model hears two or
     more for 0.4 seconds or longer, MossFormer2 SS 16K splits the sound into two voices, and SraVaani and Bodhan read each.
     Each voice goes to the speaker whose activity its loudness follows; when that is not clear, the stretch is left as it was.
     What both engines heard replaces the text there, if both voices say something and it is no less than what stood there: one
     voice after the other, the one that was talking first. Hindi and Telugu only, as Bodhan writes no other language.
   - **English in English letters.** Where our own trained file is in place ([below](#our-own-training)), Bodhan Core reads the Hindi windows a
     second time with it, and English words of the finished text take their spelling from that reading.
   When SraVaani and Bodhan are done, their vote is written as a **draft** (`transcript.html` and `transcript.md`, marked as a
   draft). `--quick` stops there: no 30B model, so far less memory and time. It is for a Mac without the trained files.
5. **One full decode** by NVIDIA Nemotron-3.5-Transcribe 30B (official NVFP4 weights, run with mlx-audio); in a noisy room a
   second one, on a high-passed copy of the audio with another chunk length. The model's own small draft head proposes four words
   ahead and the model checks them in one step, which is faster and keeps the big model's choice of word. When Bodhan does not write every Indian
   language of the recording, or could not run, a Whisper that fits the language is run as one more voter.
6. **Vote**: per ~30-second block (and from one change of language to the next) the decode that agrees most with the others
   is kept; a word nobody else has is replaced when two others agree on another, or kept with the other reading beside it when only one
   does; words the kept decode dropped come back when two others have them. Where someone talks for two seconds or more and
   the kept decode has no word, another reading is written, marked as a guess. Telugu and Hindi are written by the
   Indian-language engines wherever they hear them, also in a block that holds a sentence of each; elsewhere those engines
   only vote. What SraVaani hears decides the script there, however few words it caught: Nemotron writes one language in the
   other's letters when a recording holds both. Talk that nobody could write is listed in the receipt (`speech_but_few_words`).
7. **Clock**: Nemotron stamps some words seconds late. When a second engine fits the recording, the timeline is moved
   onto its word times (words stamped inside their true clip: 63-86% before, 91-93% now, on the test files). Bodhan's
   words are placed last, by the word times of the second engine.
8. **Scale**: after one full decode, every stretch in doubt is read again: fewer than 60% of its words confirmed, or talk
   without words. After that, stretches that are still unsettled (few confirmed words, or two decodes that differ and no third) get
   more decodes, with different context and audio, up to 6 per stretch. If most of the recording is unsettled, a
   third full decode runs instead.
9. **Feelings**: an emotion model judges the voice of each finished turn, not its words. A turn is marked only when one
   feeling is likely enough. These are guesses: on real talk only "happy" could be tested (it marked 64% of the turns with a
   laugh and 8% of the others; person by person, on the 28 tuning calls named below, 48% and 5%); the other feelings were tested on acted clips only.
10. **Out**: `transcript.html` (one page with the recording inside: a line per speaker over time, tap a word to hear it, up to
   ten places to check first; it opens on a phone without anything else), `transcript.md` (*word* = heard by one decode only; "Check these by ear" lists what never settled, with
   what the second engine heard there; "Not in this transcript" names any step that could not run), `transcript.json` (words, blocks, sounds, feelings, receipt), `transcript.srt`, and `work/`
   (every decode cached: a re-run decodes nothing again; `work/run.json` ties the cache to the recording and settings).

## Measurements

The table below is history: the first version and the 16 December version, which is the frozen baseline the
current build is judged against. The current build's numbers follow it.

Test file: 120 read clips from CS-FLEURS (Hindi-English and Telugu-English code-switched speech), joined into one
25-minute recording, plus a noisy copy and a noisy copy 35 dB down. Scorer: `eval-scripts/truth.py`. Read speech is
easier than a conversation; use these to compare versions, not as a promise for a conversation.

| Test file | Version | Word error (Hindi-Eng / Telugu-Eng / all) | Letter error (all) | Words inside their clip |
|---|---|---|---|---|
| clean | first version (English Whisper as second engine) | 20.2 / 53.8 / 33.5 | 14.2 | 63% |
| clean | 16 Dec version (picks the Hindi-tuned and Telugu engines) | 16.1 / 53.1 / 30.7 | 11.1 | 91% |
| noisy | first version | 21.6 / 65.0 / 38.8 | 15.2 | 83% |
| noisy | 16 Dec version (same two engines) | 20.0 / 63.3 / 37.1 | 15.2 | 93% |
| noisy, 35 dB down | first version | 20.1 / 61.5 / 36.4 | 13.5 | 86% |
| noisy, 35 dB down | 16 Dec version (same two engines) | 19.0 / 59.6 / 35.0 | 13.0 | 92% |
| noisy, same clips regrouped: Hindi half, then Telugu half | 16 Dec version (picked both engines by itself) | 13.4 / 52.8 / 29.0 | 11.4 | 97% |

The Telugu engine on top of the Hindi-tuned one lowered word error 32.1 -> 30.7 (clean), 37.4 -> 37.1 (noisy) and
35.8 -> 35.0 (noisy, 35 dB down). The regrouped file scores better than the interleaved one (29.0 against 37.1),
likely because each language comes in one long stretch, as in a real conversation (not tested separately).

Telugu word error is inflated by spelling and word joins in the references; letter error is the fairer number there.
Words the tool marks as confirmed are right 72-77% of the time, unmarked words 6-26%.
Engines alone on the clean file: Nemotron's best single decode 36.3% word error, the Hindi-tuned Whisper 41.1%
(12.5% on the Hindi-English half, 84.9% on Telugu), Whisper large-v3 in Telugu 63.7%, in English 83.7%.

**Current build against the 16 Dec version.** On real conversation (DiarBench held-out set, online meetings, meetings in a
room and YouTube: 42 Telugu and 42 Hindi recordings, 139 samples; scorer `eval-scripts/strict.py`, where vowels and the script count):

| Held-out talk | Letter error, 16 Dec -> now | Word error, 16 Dec -> now |
|---|---|---|
| Telugu | 77.5 -> 31.4 | 90.2 -> 46.5 |
| Hindi | 36.0 -> 22.5 | 43.8 -> 28.1 |

With an English word accepted in either script, as the benchmark's own paper scores it, the word error is 45.4 (Telugu) and
25.3 (Hindi). **Correction, 25 Dec 2026:** the scorer used before that day counted an English word that the reference gives in
both scripts, `नो (no)`, as two words, and marks such as `[laughter]` as missed words. The error rates published until then
(48.2 and 33.9) were too high, Hindi most. The recordings and the transcripts scored are the same.

Most of the Telugu gain is the script: the 16 Dec version wrote much Telugu talk in Latin letters. With both sides
romanised the letter error still falls, 55.0 -> 26.8 (Telugu) and 24.3 -> 19.6 (Hindi). This talk is hard: between a quarter
and a half of the words are still wrong. On the tuning recordings about a fifth of all words are said while someone else
talks, and half of those are written by no engine at all.

**What taking voices apart brings.** Counted by speaker (cpWER: right words under the wrong name are wrong; an English word in
either script is right), against the version of 23 Dec on the same recordings: Hindi 29.7 -> 27.9 (95% interval of the change -2.8
to -1.1; 26 of 42 recordings better, 6 worse), Telugu 50.0 -> 49.3 (-1.1 to -0.4; 28 better, 5 worse). Read as one stream of words,
Hindi went 28.8 -> 28.1 and Telugu stayed the same (46.4, now 46.5).

The pass rules were fixed before the runs. No setting was fitted to these calls, but versions were scored on them nine times, and one
earlier guard was left out because it did worse there. Measured with saved decodes of the main engine (commit a73e7e3), two over
each whole recording. This version decodes a second time only where the readings disagree; on the tuning calls that changed the word error by
0.0 (Hindi) and 0.1 (Telugu) points, and it was not scored on the held-out calls by itself.

**Recordings that hold both Hindi and Telugu.** The calls above hold one language each (with English). In a two-hour file made of
13 such calls and the noisy test file, the Telugu calls had 43.7% word errors against 34.8% when each is transcribed alone: the
votes had shut out the better Telugu engine. Now it is 35.4% there, and the Hindi calls 29.7%, the same as alone. These calls were
used for tuning, and these four numbers are from the scorer of before 25 Dec, which reads high. Left over: near a change of language a few words can still come out in the other language's letters.

On the two read-speech test files above (they were used for tuning, so this is a check and no proof; scorer
`eval-scripts/regression.py`), word error Hindi-Eng / Telugu-Eng / all went 16.3 / 51.9 / 30.3 -> 13.2 / 24.1 /
17.5 (clean) and 20.4 / 59.5 / 35.9 -> 18.6 / 29.0 / 22.7 (noisy), with 99.3% and 98.9% of the words inside their clip.

**Known limit.** In a stretch of pure English talk inside a Hindi or Telugu recording, Bodhan can write the English
in Indic letters. A guard against it cost Hindi accuracy on the held-out calls, so it is not in; our own training (next part) removes
most of it in Hindi. Bodhan is left out only when nearly the whole recording is English.

**Known limit.** A block where Bodhan repeats itself is given to the other engines, to keep a decode loop out of the
transcript. A speaker who really repeats a phrase five times triggers it too (once on the held-out calls), and that
block is then written less well.

**Known limit.** Where one decode is made of two windows, a sentence that is really said twice, once on each side of the
joint, stands once in that decode. The other decodes join elsewhere and usually bring it back.

**Known limit.** Where the transcript goes from one decode to another and the two heard the same talk differently, that talk
can stand twice; the second reading is marked as a guess.

**Known limit.** Votes count within one run. Two spellings of one word ("CEO", "chief executive officer") do
not merge, and `focus` decodes from an earlier run do not vote in a later one, so the transcript can print a
minority reading. Before quoting a word the decodes split on, run `focus` on that passage.

### The strict count

The README counts what a reader would call a wrong word. Not counted there: the same sound in other letters or another spelling, a space, digits against number words,
fillers, a word said twice in a row, and 520 close pairs that an AI, not told which program wrote them, read one by one and found to mean the same; no native speaker has checked
that list. Hindi 9.0 = 2.5 missed + 3.1 added + 3.4 other words, Telugu 16.7 = 7.0 + 3.5 + 6.1. The 17 calls are those under 3 minutes and three longer ones
in each language, drawn at random; the strict count on them is 15.5 and 35.8. "A fresh install" is there the released models on the same clips, told the language, one reading each
(11.0 and 21.5; strict 20.9 and 41.4); the program itself follows five readings and finds the language alone. On the read sentences: 6.1, strict 13.1.

Strictly, words wrong or under the wrong speaker, on all 28 tuning calls (14 Hindi, 14 Telugu), where only an English word may be in either script. The Hindi calls left out of the
17 are the harder ones, so the README's Hindi number would be higher on all 28:

| | Hindi talk | Telugu talk |
|---|---|---|
| A fresh install | 26.5% | 40.9% |
| With our two files | 22.0% | 37.2% |
| `--full`, the 30B model and the vote, also with our files | 28.3% | 46.1% |

All of this was measured with the models as published. The small copies that setup makes cost 0.0 (Hindi) and 0.2 (Telugu) more by the README's count, 0.2 more by the strict one.

## Names and jargon

`dictionary.py` keeps your own words in `~/.config/mixscribe/names.txt`, one a line: `Kubernetes` is expected in every recording, `kuber netis = Kubernetes` also says how it
once came out and is put right wherever it comes out so again. `mixscribe fix` writes the corrections of one recording into its folder (`fixes.txt`) and renders the
transcript anew without any model. What it learns for later: the pair, when the wrong words are nobody's everyday words; only the right word, when it is a name; nothing, when both are
everyday words (word counts from [wordfreq](https://github.com/rspeer/wordfreq), 3.5 on its Zipf scale and above; Telugu has no counts there, so a Telugu word is taken as an everyday one). A corrected word keeps
what it was in `transcript.json` ("was").

`--terms` and the dictionary tell the reader of people's own tracks what to expect. The list is a tree of word pieces: a text
that spells a listed name gets a small push with every piece, and loses all of it when the word turns out to be another one (method:
[whisper-ctc-trie-biasing](https://github.com/hannan72/whisper-ctc-trie-biasing), MIT). Measured on the 28 tuning calls with lists of 100 names, a call's own names
among names from other calls; the strength was chosen on the same calls: Telugu 212 of 334 spoken names written right without the list, 273 with it, and about 11 more
that nobody said; Hindi 24 and 27 of 64, none that nobody said. All words by speaker: Telugu 37.34 -> 37.06, Hindi 21.84 -> 21.89 % wrong. The way with the 30B
model takes only `--terms`, in its prompt.

## Our own training

Bodhan's licence allows fine-tuning, so on 26 and 27 Dec 2026 we trained small add-ons (LoRA, rank 32, attention and feed-forward
layers, strength 0.2) for its two models. They learned from the tuning half of Indic DiarBench and from open talk (IndicVoices and
Vaani, both CC BY 4.0). No held-out recording was in it: the two halves share no recording. **The files are not published.** mixscribe
uses them when they lie in `~/.cache/mixscribe/tuned/` and works without them; the receipt in `transcript.json` names the ones used.

| File | What it does |
|---|---|
| `hi-spelling.pt` | Core reads the Hindi windows once more. Only one thing is taken from that reading: English words in English letters ("that" where the released model writes "दैट"). |
| `te.pt` | Flex reads Telugu with it in place of the released weights. Since 28 Dec 2026 the average of three copies trained alike from other seeds (rank 96). |

One look at the held-out calls, with the pass rule fixed before it; both sides use the same saved readings of all other engines (word
error, 95% interval of the change with whole recordings redrawn):

| Held-out talk | Released models | With our training | Change |
|---|---|---|---|
| Hindi, script counts | 28.2 | 25.8 | -4.5 to -1.1 |
| Hindi, English in either script | 25.4 | 24.4 | -2.8 to -0.2 |
| Hindi, by speaker | 27.7 | 26.9 | -2.3 to -0.2 |
| Telugu, script counts | 46.5 | 44.5 | -3.0 to -1.3 |
| Telugu, English in either script | 45.5 | 43.9 | -2.5 to -0.8 |
| Telugu, by speaker | 48.5 | 46.9 | -2.5 to -0.9 |

- One Hindi call with long English stretches carries a good part of the Hindi gain (44.7 -> 29.2); without it the first row reads 27.1 -> 25.6.
- The price: a right Hindi word sometimes becomes an English one (मामा, "my"), 35 times in 838 respelled words on 14 tuning calls. The word
  keeps what it was in `transcript.json` ("was").
- What failed: the trained Hindi reader in the vote itself (it left words out), clips of a whole room as training material, and a third
  Hindi model as one more voter. The log has the numbers.
- Read speech, light mode, clean / noisy: 17.7 -> 14.8 / 23.8 -> 21.0. These clips were in no training.

## Other languages

Built and measured on Hindi, Telugu and English. A first look at four others, one three-minute file of joined read clips
each (FLEURS), word error: English 3.9%, Spanish 2.2%, Russian 10.6%, Tamil (named) 27.6%. Nemotron also writes the languages below. One of them is recognised by
itself when it is clearly heard, and is then transcribed together with English; or name it with `--languages`.

Arabic, Bulgarian, Croatian, Czech, Danish, Dutch, Estonian, Finnish, French, German, Greek, Hebrew, Hungarian,
Indonesian, Italian, Korean, Latvian, Lithuanian, Maltese, Norwegian, Polish, Portuguese, Romanian, Russian, Slovak,
Slovenian, Spanish, Swedish, Tagalog, Turkish, Ukrainian, Vietnamese.

Other Indian languages (Tamil, Kannada, Malayalam, Bengali, Gujarati, Punjabi, Odia, Marathi, Urdu) must be named; if
one is clearly heard and was not named, the tool says so. Chinese, Japanese and Thai are left out: they have no spaces between
words, and every step here counts words.

## Setup, memory and time

`install.py` makes `.venv` from `uv.lock`, the exact package versions the numbers here were measured with, and picks the build of
[MLX](https://github.com/ml-explore/mlx) for the computer: Apple's graphics chip, an NVIDIA card on Linux (`mlx-cuda-12`, driver 550 or newer) or the processor
(`mlx-cpu`; Linux needs glibc 2.35, so Ubuntu 22.04 or later). A command `mixscribe` that belongs to something else is left alone. Nothing runs on torch: a package of ours names it for a conversion that is never done here, so
the install leaves it out. ffmpeg is taken from the system, else from the package `imageio-ffmpeg`.

`mixscribe setup` is the only step that uses the network. SraVaani and Bodhan's two models are gated: their makers want you to accept the terms once, with
the account your Hugging Face token belongs to. Setup says which are missing and fetches the models one by one, about 13 GB in all. Of each it keeps a small copy in `~/.cache/mixscribe/models` (`small.py`):
matrices in 8 bits a number, unpacked to half precision when the model loads, so the speed is the same and our training still fits on top. Together 3.4 GB; with Whisper the published files were 15.5.
The price, 33 of our tuning calls (16 Telugu, 17 Hindi; 33,800 words), published weights against small copies, the whole program, words wrong by speaker: Telugu 28.7 and 28.9, Hindi 16.6 and 16.8;
without mistakes that only change the spelling 16.5 and 16.6, 12.9 and 12.9. 4 bits (2.0 GB) gave 16.9 and 13.5 and was not taken (30 Dec 2026).
Our trained files had calls of this half in their training, so only the difference between the copies counts here, not the numbers themselves.
MossFormer2 is small and only goes to half precision; Nemotron Diarization stays as published.
With `--full` it fetches another 27 GB: the 30B model, which other languages need, Whisper large-v3, a Hindi reader for Hindi beside other languages and the noise filter. If one cannot run, mixscribe says why and goes on without it.

Bodhan runs on MLX here (`bodhan_mlx.py`), held number for number against the released torch code by `eval-scripts/bodhan_mlx_check.py`; only that check and
the training scripts still need the torch environment `eval-scripts/bodhan_torch.py` makes (`~/.cache/mixscribe-ext/bodhan-venv`, about 1 GB).

**On a processor** (Linux and Windows without NVIDIA) MLX lacks two things, and `processor.py` brings them: its Linux package has the plain reference BLAS, so
matrix products go to the OpenBLAS inside scipy's package (13.8 s became 0.2 s), and exp, softmax and erf go through numpy and scipy (4 to 6 times faster). It also
switches off MLX's compile, which wants a C++ compiler on the machine. If any of this does not fit a system, the text is the same and only slower.
**On a Mac's Neural Engine** (`neural.py`): MLX fills the graphics chip and leaves this engine idle. Part of the feelings model runs there: Bodhan tells the text of every clip
the moment it ends, and turns that nothing unread can still change are judged at once, while Bodhan writes on. What is left after the text goes to the graphics chip. ONNX Runtime brings the
model there; the file it wants is written straight from the weights, no other package is needed. The engine counts in half precision only and not every step survives that: the
first layers, which turn sound into frames, and the last two of 24 stay on the graphics chip. `mixscribe setup --neural` prepares it, about 20 seconds and 0.6 GB (macOS keeps as much again in a cache
of its own), and holds it against the graphics chip on a made-up voice: 1 % apart here, and where it is more than 3 % the engine is not used. After a new macOS it is left out until you run that again. With and
without the engine, five recordings gave the same transcript line for line, feelings included; no share moved by more than 0.02. It saves about 2 seconds a recording (two runs each of the
25-minute file and the Telugu call, in turns: 39 s against 41 and 43 s against 46). `MIXSCRIBE_DEVICE=cpu` leaves it out too.

On NVIDIA, MLX compiles small programs at run time with CUDA's headers; the install brings them (`nvidia-cuda-runtime-cu12`), because those of the machine can be of
another version.

**The same words on other systems?** Nearly. A graphics chip computes in half precision, a processor in full, and where a word was a close call it can fall the other
way. One minute each of two real conversations, a fresh install, the Mac's graphics chip against its processor: Telugu 129 of 129 words the same; Hindi 230 of 238, the
other 8 nearly all in one place, where two people begin to talk at once. Whole runs on Linux against the Mac, the same two minutes: NVIDIA T4 123 of 129 and
237 of 238; processor 129 of 129 and 230 of 238 (30 Dec 2026).

To see for yourself that nothing leaves the Mac, run it with the network blocked by macOS:

```bash
sandbox-exec -p '(version 1)(allow default)(deny network*)' mixscribe call.m4a
```

Checked on 30 Dec 2026 with the 25-minute mixed file, read person by person: the same 2,596 words as without the block.
The vote with the 30B model (`--full`) was not run this way.

With the 30B model (`--full`), Apple silicon with 64 GB of memory: a run peaks at 26 to 28.5 GB, counting the engines that run as processes of their
own (eighteen whole runs, 3 seconds to 2 hours 9 minutes, in six languages; the version before this one peaked at 44 GB).
Time: about a third of the recording's length on recordings of 25 minutes or more (M4 Max; 40 minutes for the two-hour file),
half a minute to two minutes for a short clip. When the run ends, or is stopped or killed, those processes end with it. Run one recording at a time.

Light mode (`--quick`, 26 Dec 2026, the two 25-minute read-speech files, beside other work on the Mac):

| | Clean | Noisy |
|---|---|---|
| Draft to read | 81 s | 112 s |
| Whole run | 119 s | 148 s |
| Memory at peak, every process counted | 10.8 GB | 12.0 GB |
| Word error, light mode / full version of 23 Dec | 17.7 / 17.5 | 23.8 / 22.7 |

These files were used for tuning. On talk in other languages than Hindi and Telugu light mode is not used: the full run takes over.

## Models and licences

| Model | Job | Licence on its card |
|---|---|---|
| [Nemotron 3.5 Transcribe 30B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4) | the main decodes | OpenMDW 1.1 |
| [Bodhan Indic-Transcribe](https://huggingface.co/bodhan-ai) Core and Flex, by Bodhan AI | write Hindi (Core) and Telugu (Flex) | Indic Open Model License, gated |
| [SraVaani 1.5](https://huggingface.co/ARTPARK-IISc/SraVaani-1.5) | word times, language changes, a vote | MIT |
| [Whisper large-v3](https://huggingface.co/mlx-community/whisper-large-v3-mlx) | only with `--full`: which language; a vote where Bodhan does not write | MIT |
| [Whisper Hindi2Hinglish Apex](https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Apex) | only with `--full`: stands in for Hindi when Bodhan cannot run | Apache 2.0 |
| [Nemotron 3 Diarization](https://huggingface.co/mlx-community/Nemotron-3-Diarization) | who talks when | see its card |
| [BEATs, PretrainedSED](https://github.com/fschmid56/PretrainedSED) | sounds that are not words | MIT |
| [WavLM emotion, 3loi](https://huggingface.co/3loi/SER-Odyssey-Baseline-WavLM-Categorical) | how a speaker sounds | MIT |
| [MossFormer2 SE 48K](https://huggingface.co/starkdmi/MossFormer2_SE_48K_MLX) | only with `--full` and for other languages: noise filter | Apache 2.0 |
| [MossFormer2 SS 16K](https://huggingface.co/starkdmi/MossFormer2_SS_2SPK_16K_MLX) | takes two voices apart | Apache 2.0 |

Check each card before any use beyond running it on your own machine.

## Test data and credits

The test data keeps its own licences:

- **CS-FLEURS** (Yan et al., Interspeech 2025; `byan/cs-fleurs`): reference sentences and transcripts of its read clips are in
  `eval-data/`. CC BY 4.0 for non-commercial use, as its dataset card states.
- **Indic DiarBench** (Mehendale et al., Interspeech 2026; `sarvamai/indic-diarbench`): its card and scores per recording only.
  CC BY 4.0.

No audio is in this repository.

## Files

- `mixscribe/`: `cli.py` (the command and the auto-scaling loop), `pipeline.py` (decoding plans, retiming, the vote),
  `engines.py`, `bodhan.py` and `bodhan_mlx.py` (Bodhan), `child.py` (child engines end with the run), `audio.py`, `denoise.py` (MossFormer2 copy for noisy rooms), `voices.py` (two people at once), `speakers.py`, `sounds.py`
  (sounds that are not words), `feelings.py` (how a speaker sounds), `text.py`,
  `dictionary.py` (your words and corrections),
  `page.py` and `page.html` (the page), `small.py` (the small copies of the models), `ready.py` (`mixscribe setup`), `system.py` (what differs between macOS, Linux and Windows), `device.py`, `processor.py` and `neural.py` (what it computes on), `finder.py` (the right-click entry on a Mac), `selfcheck.py`.
- `eval-data/`: the test clips and their reference texts. `eval-scripts/`: the scorers and experiments
  (`truth.py`, `rebuild.py` to recombine cached decodes, `build_long.py` to rebuild the test files).
- `eval-data/screen/LOG.md`: the experiment log, with everything that was tried and dropped.
