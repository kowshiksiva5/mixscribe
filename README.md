# mixscribe

**Audio in, transcript out, on your own Mac.** Made for recordings where people switch between Hindi, Telugu and English,
often inside one sentence. It uses open models only, and the recording never leaves the machine.

```bash
mixscribe call.m4a
```

The transcript appears in `call.mixscribe/`. `transcript.html` is one page to read and listen to: tap a word to hear it, and
start with its short list of places to check. The same text is there as `.md`, `.json` and `.srt`. It looks like this (made-up
example):

> **[00:12] Speaker 0:** నేను report పంపించాను, please check చేయండి
>
> **[00:16] Speaker 1:** हाँ, मैंने देखा. *Friday* तक finish हो जाएगा? [laughs]
>
> **[00:21] Speaker 0 (sounds happy):** Yes, definitely.

A word in *italics* was heard by one engine only, so check it by ear. Sounds and feelings are a model's guesses.

## Architecture

In our tests no single open model was best at all three languages. So mixscribe lets several read the same audio and vote.

```mermaid
flowchart TD
    A["Recording"] --> B["<b>1. Listen</b><br/>level, noise, speakers, languages"]
    B --> M & S & D & N & E
    M --> S & D
    subgraph read ["2. Read"]
        S["<b>SraVaani</b><br/>word times,<br/>language changes"]
        D["<b>Bodhan</b><br/>Hindi and<br/>Telugu text"]
        N["<b>Nemotron 30B</b><br/>the whole text"]
        E["<b>BEATs</b><br/>laughs, phone,<br/>music"]
        M["<b>MossFormer2</b><br/>two at once:<br/>one file per voice"]
    end
    S & D --> F["Draft"]
    S & D & N --> V["<b>3. Vote</b><br/>on every 30 seconds;<br/>unsure parts are decoded again"]
    V --> W["<b>4. Finish</b><br/>feelings, list of what is unsure"]
    E --> W
    W --> O["Transcript"]
```

1. **Listen.** Set the level, filter noise in a noisy room, find who talks when (Nemotron Diarization) and which languages
   are spoken (Whisper large-v3).
2. **Read.** SraVaani, Bodhan and BEATs run first, in processes of their own, and are gone before the 30B model loads. That
   keeps the peak under 32 GB, and their text is a first draft you can read while the big model works. Where two people talk
   at once, MossFormer2 takes the voices apart and SraVaani and Bodhan read each one.
3. **Vote.** For each 30 seconds, the reading that agrees most with the others is kept; Hindi and Telugu come from the engines
   made for them. The 30B model reads clear speech once and stretches in doubt again, up to six times.
4. **Finish.** Talk that one reading skipped is taken from another and marked as a guess. WavLM guesses how each speaker
   sounds. What nobody could write is listed in the receipt (`transcript.json`), so nothing goes missing in silence.

**With our own trained files there is a lighter way, and it is the normal one:** every person's talk is cut out and read by itself by Bodhan, without
the 30B model. On 15 calls kept for this check 22.6% of the words were wrong or under the wrong speaker, against 29.8% for the vote above, with 5 to 8 GB of memory instead of 28. The
files are not part of this repository, so a fresh install votes as drawn. 25 minutes of talk take about half a minute, more where people often talk at once.

Every step in full: [docs/DETAILS.md](docs/DETAILS.md).

## How good it is

Words wrong on 139 samples of real conversation (online meetings, meetings in a room, YouTube) that were kept out of tuning
([Indic DiarBench](https://huggingface.co/datasets/sarvamai/indic-diarbench)); lower is better:

| | 16 Dec 2026 | 23 Dec 2026 | Now | Now, with our training |
|---|---|---|---|---|
| Hindi talk | 43.8% | 28.8% | 28.2% | **25.8%** |
| Telugu talk | 90.2% | 46.4% | 46.5% | **44.5%** |
| Hindi, right words under the wrong speaker count as wrong | not measured | 29.7% | 27.7% | **26.9%** |
| Telugu, the same | not measured | 50.0% | 48.5% | **46.9%** |

(The last two rows accept an English word in either script.)

**A fresh install gives the "Now" column.** The last column needs two small files that we trained ourselves, which are not part of this
repository: [how they were made](docs/DETAILS.md#our-own-training).

This talk is hard: between a quarter and a half of the words are still wrong, a good part of them where people talk at the
same time. Until 25 Dec 2026 this table showed higher numbers, because our scorer counted some right words as wrong. Clear
recordings do much better: 17.5% on clean read sentences that mix English with Hindi or Telugu (used for tuning, scored more
leniently), and 14.8% in light mode with our training. A run takes about a third of the recording's length on an M4 Max, light mode (`--quick`) about a tenth.

Know before you rely on it:

- Check quotes by ear, above all the words in italics. `mixscribe focus` decodes one passage eight more times.
- Near a change of language, a few words can come out in the other language's letters.
- About one reported sound in five is wrong. Of the feelings, only "happy" was tested on real talk.

## Install

Needs an Apple Silicon Mac (tested on one M4 Max with 64 GB of memory), [uv](https://docs.astral.sh/uv/) and ffmpeg.

```bash
brew install ffmpeg
git clone https://github.com/kowshiksiva5/mixscribe.git && cd mixscribe
uv venv --python 3.12
uv pip install -r requirements.lock.txt -e .   # the tested versions
source .venv/bin/activate
hf auth login                                  # free Hugging Face account
HF_HUB_OFFLINE=0 mixscribe some.m4a            # first run: fetches about 38 GB
```

Before the first run, accept the terms of Bodhan's two models with that account:
[core](https://huggingface.co/bodhan-ai/indic-transcribe-core) and
[flex](https://huggingface.co/bodhan-ai/indic-transcribe-flex). Without them mixscribe still runs, less well, and says so.

## Use

**Names:** put the people, companies and products you talk about into `~/.config/mixscribe/names.txt`, one a line. With the trained files
in place they are expected in every recording: on 14 Telugu calls 82% of the listed names came out right instead of 63%, on 14 Hindi calls
42% instead of 38%. The price is a wrong one now and then, so list what you really talk about.

**Without a terminal:** run `mixscribe finder` once. From then on, right-click a recording, a video or a folder in Finder and choose
Quick Actions, Transcribe. The page opens by itself when it is ready.

```bash
mixscribe monday.m4a tuesday.m4a Calls/        # several, one after the other; of a folder, all that are not done yet
mixscribe call.m4a --open                      # opens the page when it is ready
mixscribe call.m4a --names "0=Asha,1=Me"       # name the speakers later
mixscribe call.m4a --terms "Kubernetes,Priya"  # names and jargon to expect
mixscribe call.m4a --languages tamil,english   # see docs/DETAILS.md
mixscribe call.m4a --english                   # adds an English translation
mixscribe call.m4a --quick                     # no 30B model: 25 min of talk in 2.5 min, 12 GB
mixscribe call.m4a --full                      # always with the 30B model
mixscribe focus call.mixscribe 05:10-05:50     # 8 more decodes of a passage
mixscribe selfcheck                            # built-in checks, no model
```

## Licence and credits

The code is under the [MIT licence](LICENSE). The models are the work of NVIDIA, Bodhan AI (Indic-Transcribe), ARTPARK-IISc
(SraVaani), OpenAI (Whisper) and others, and keep their own licences: check the
[list](docs/DETAILS.md#models-and-licences) before any use beyond running them on your own machine. The test data comes from
CS-FLEURS (CC BY 4.0, non-commercial) and Indic DiarBench (CC BY 4.0); [credits](docs/DETAILS.md#test-data-and-credits).
No audio is in this repository.
