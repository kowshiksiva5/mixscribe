# mixscribe

**Audio in, transcript out, on your own computer: macOS, Linux or Windows.** Made for recordings where people switch between Hindi, Telugu and English,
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

A word in *italics* was heard by one reader only, so check it by ear. Sounds and feelings are a model's guesses.

## Architecture

In a conversation people talk into each other and change language mid-sentence. So mixscribe first gives every person a track of their own, then reads
each track with the models that know its language best.

```mermaid
flowchart TD
    A["Recording"] --> B["<b>1. Listen</b><br/>who talks when, which languages, how loud"]
    B --> C["<b>2. Take apart</b><br/>one track for each person;<br/>two at once: MossFormer2 splits the voices"]
    B --> E["<b>BEATs</b><br/>laughs, phone, music"]
    C --> S["<b>3a. SraVaani</b><br/>when each word was said,<br/>where the language changes"]
    S --> D["<b>3b. Bodhan</b><br/>the text: Core for Hindi,<br/>Flex for Telugu"]
    W["Your dictionary"] --> D
    D --> F["<b>4. Put together</b><br/>turn by turn, your corrections,<br/>feelings, list of what is unsure"]
    E --> F
    F --> O["Transcript"]
```

1. **Listen.** Set the level, find who talks when (Nemotron Diarization).
2. **Take apart.** Cut every person's talk out of the recording. Where two talk at once, MossFormer2 takes the voices apart.
3. **Read.** SraVaani gives each word its time. Bodhan tells Hindi from Telugu turn by turn, writes the text and expects the words of your dictionary.
4. **Put together.** The words go back to their place, turn by turn. WavLM guesses how each speaker sounds. What nobody could write is listed in the receipt
   (`transcript.json`), so nothing goes missing in silence.

Each model runs in a process of its own and is gone when its part is done: 5 to 8.5 GB of memory. Every engine is an MLX program, so the same code runs on Apple's graphics
chip, an NVIDIA card or a plain processor. `mixscribe setup --neural` also puts most of the feelings model on a Mac's Neural Engine: two seconds less a recording for 1.1 GB. `--full` is another way for other languages: a 30B model reads the whole room and all engines vote (28 GB, Mac only so far).

Every step in full: [docs/DETAILS.md](docs/DETAILS.md).

## How good it is

Of 100 words said, how many are missed, added or heard as another word. Counted speaker by speaker on 17 real conversations with several people, 7 Hindi and
10 Telugu ([Indic DiarBench](https://huggingface.co/datasets/sarvamai/indic-diarbench), online meetings, meetings in a room, YouTube); lower is better:

| | Hindi talk | Telugu talk |
|---|---|---|
| **A fresh install** | about 11 | about 22 |
| With two small files we trained ourselves ([not published](docs/DETAILS.md#our-own-training)) | 9.0 | 16.7 |

The right word in other letters or another spelling is no mistake here, nor is a space, a number in digits or an "um". So do not hold these numbers against another
tool's word error rate: [the strict count](docs/DETAILS.md#the-strict-count) is higher. These calls helped to choose settings and the Hindi ones are on the easier side, so take the
numbers as a comparison, not as a promise; no call was in the training of the copy that read it. This talk is hard: many of the wrong words lie where people talk at the same time. On clear
read sentences that mix the languages it is about 6 of 100 with our files.

In a blind test of 30 Dec 2026 on the same 17 calls (with our files, against Bodhan's models alone; two judges, names hidden) mixscribe lost far fewer
passages, and wrote more words that the reference does not have. Most of those were quiet talk that the reference leaves out. For bare text of one
speaker, Bodhan Core alone does as well.

Know before you rely on it:

- Check quotes by ear, above all the words in italics.
- A fresh install writes many English words of Hindi talk in Hindi letters: about 10 of every 100 words.
- Near a change of language, a few words can come out in the other language's letters.
- About one reported sound in five is wrong. Of the feelings, only "happy" was tested on real talk.

## Install

Needs [uv](https://docs.astral.sh/uv/), git and 10 GB of free disk for the setup, which keeps about 4 GB of it: it fetches the models one by one, packs each into a small copy and lets go of the big one. Nothing else: uv brings Python, and ffmpeg comes along.

```bash
git clone https://github.com/kowshiksiva5/mixscribe.git
cd mixscribe
uv run --no-project install.py     # picks the build for your computer
mixscribe setup                    # says what is missing, then fetches the models
```

Three of the models are free but want you to agree to their makers' terms first. `mixscribe setup` names them, with the links.

| Computer | It computes on | Tested |
|---|---|---|
| Mac with Apple silicon | its graphics chip | M4 Max: 25 minutes of talk in half a minute to a minute, 8 GB |
| Linux | an NVIDIA card (driver 550 or newer), else the processor | whole transcripts on both. NVIDIA T4: about a minute for a minute of talk, the first run a few minutes more while it prepares for the card. Four older processor cores: 8 minutes for a minute of Hindi, 29 for Telugu |
| Windows | the processor (NVIDIA publishes two libraries it would need for Linux only) | no whole transcript yet. [GitHub's check](.github/workflows/check.yml) installs it there and runs the built-in checks and one of the models |

`MIXSCRIBE_DEVICE=cpu` makes any of them use the processor alone.

## When a word is wrong

**On the page:** tap the word (or mark several), press *Fix this word*, type what was said. *Copy fixes* gives one command for the terminal. It puts the
transcript right in a second or two; no model runs. The recording must still lie where it was, or next to the transcript's folder.

```bash
mixscribe fix call.mixscribe "kuber netis = Kubernetes"    # everywhere in this transcript
mixscribe fix call.mixscribe "03:12 cut = kite"            # only there; a later fix may change an earlier one
mixscribe words "Priya" "Kubernetes"                       # words to expect in every recording
mixscribe words                                            # shows your dictionary
```

**It learns:** a corrected name goes into your dictionary (`~/.config/mixscribe/names.txt`, a plain list). Every later recording is read with these words
in mind, and what came out wrong once is put right by itself. Everyday words are not learned, or every *cut* would become a *kite*. On 14 Telugu calls
82% of the listed names came out right instead of 63%, on 14 Hindi calls 42% instead of 38% (with our trained files).

## Use

```bash
mixscribe monday.m4a tuesday.m4a Calls/        # several, one after the other; of a folder, all that are not done yet
mixscribe call.m4a --open                      # opens the page when it is ready
mixscribe call.m4a --names "0=Asha,1=Me"       # name the speakers later
mixscribe call.m4a --terms "Kubernetes,Priya"  # words to expect in this recording only
mixscribe call.m4a --languages tamil,english   # other languages, and English alone, need `mixscribe setup --full`
mixscribe call.m4a --english                   # adds an English translation
mixscribe call.m4a --full                      # the 30B model reads along: needs a Mac with 64 GB and `mixscribe setup --full`
mixscribe focus call.mixscribe 05:10-05:50     # 8 more decodes of a passage
mixscribe selfcheck                            # built-in checks, no model
```

**On a Mac without a terminal:** run `mixscribe finder` once. From then on, right-click a recording, a video or a folder in Finder and choose
Quick Actions, Transcribe. The page opens by itself when it is ready.

## Licence and credits

The code is under the [MIT licence](LICENSE). The models are the work of NVIDIA, Bodhan AI (Indic-Transcribe), ARTPARK-IISc
(SraVaani), OpenAI (Whisper) and others, and keep their own licences: check the
[list](docs/DETAILS.md#models-and-licences) before any use beyond running them on your own machine. The test data comes from
CS-FLEURS (CC BY 4.0, non-commercial) and Indic DiarBench (CC BY 4.0); [credits](docs/DETAILS.md#test-data-and-credits).
No audio is in this repository.
