"""mixscribe: transcribe recordings, above all those where people switch between Hindi, Telugu and English.

  mixscribe setup                                 once, after the install: fetches the models
  mixscribe call.m4a                              audio in, transcript out: read transcript.html
  mixscribe monday.m4a tuesday.m4a Calls/         several, one after the other; of a folder, every recording not done yet
  mixscribe finder                                puts "Transcribe" into Finder's right-click menu, for days without a terminal
  mixscribe call.m4a --full                       the 30B model reads along: slower, up to 32 GB of memory
  mixscribe call.m4a --names "0=Asha,1=Me"        name the speakers once you know them (instant, nothing is decoded again)
  mixscribe words "Kubernetes" "Priya"            the dictionary: words to expect in every recording
  mixscribe fix call.mixscribe "cooper = Kubernetes"   puts a word right, at once, here and in later recordings
  mixscribe focus call.mixscribe 05:10-05:50      decode the lines that matter several more times
  mixscribe selfcheck

Built and measured on Hindi, Telugu and English. A recording in another language the engine knows is recognised by
itself, or named with --languages; those languages are not measured.
Everything runs on this computer. The models are read from the local Hugging Face cache and the network is not used;
only mixscribe setup fetches what is missing.
"""
import argparse
import base64
import collections
import concurrent.futures
import contextlib
import hashlib
import itertools
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

os.environ["PYTHONSAFEPATH"] = "1"  # the engines start with python -m: never from a folder called mixscribe where the user happens to be
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # before any model library is loaded: read models from disk, ask the network nothing

from . import audio, bodhan, denoise, dictionary, feelings, finder, neural, page, pipeline, small, sounds, speakers, system, tracks, voices  # noqa: E402
from .child import Helper  # noqa: E402
from .device import GPU  # noqa: E402
from .engines import HINGLISH, NEMOTRON, SRAVAANI_WRITES, TRANSLATE, WHISPER, Nemotron, language_shares, prompt_for, second_opinion  # noqa: E402
from .sravaani import native_opinion  # noqa: E402
from .text import script_of, script_runs  # noqa: E402

RECORDINGS = {".m4a", ".mp3", ".wav", ".aac", ".ogg", ".opus", ".flac", ".aiff", ".aif", ".caf", ".amr", ".3gp", ".wma", ".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}
PACKED = "base64:"  # a correction as the page writes it on Windows
ONE_AT_A_TIME = Path.home() / ".cache/mixscribe/running"  # a run holds this file, the next one waits: two would need twice the memory
CLEARLY, MIN_SHARED = 1.25, 20  # another engine is also run when it shares this much more with the first decode on some sample
ALSO = 0.5  # ... or when it shares at least half as many words as the best one over all samples: one more voter, a better transcript
INDIC_SCRIPTS = {"hi", "te", "ta", "kn", "ml", "bn", "gu", "pa", "or"}
# The script each Indic language is written in (text.script_of codes): what SraVaani is locked to and checked against.
WRITTEN_IN = {"hindi": "hi", "marathi": "hi", "telugu": "te", "tamil": "ta", "kannada": "kn", "malayalam": "ml",
              "bengali": "bn", "gujarati": "gu", "punjabi": "pa", "odia": "or"}
SPOKEN_NATIVE = 0.5  # share of SraVaani's words in an Indic script above which the talk is taken to be Indic speech
START_TIME, SECOND_DECODE = (45.0, 0.13), 0.09  # what a run takes on an M4 Max: seconds, then shares of the recording's length
QUICK_TIME, QUICK_NOISE = (45.0, 0.05), 0.02  # the same for --quick: 119 s for 25 minutes, 148 s in a noisy room (26 Dec 2026)
LIGHT_TIME, SPLIT_TIME = (15.0, 0.013), 0.085  # the same for the light way (each_alone), and per second the splitter hears: 16 s for 1 minute, 34 s for 25, 102 s for a 32-minute meeting with 163 overlaps (29 Dec 2026, the Mac busy with other work)
ENGLISH_TALK = 0.1  # ... and below which it is English talk (0 to 0.05 there; 0.2 in a call that is one fifth Hindi)
LANGUAGE_CODES = {"hindi": "hi", "telugu": "te", "tamil": "ta", "kannada": "kn", "malayalam": "ml", "bengali": "bn", "gujarati": "gu",
                  "punjabi": "pa", "odia": "or", "marathi": "mr", "urdu": "ur", "english": "en"}
# The other languages the main engine knows, less Chinese, Japanese and Thai: no spaces between words, and every step here counts words.
ELSEWHERE = {"arabic": "ar", "bulgarian": "bg", "croatian": "hr", "czech": "cs", "danish": "da", "dutch": "nl", "estonian": "et",
             "finnish": "fi", "french": "fr", "german": "de", "greek": "el", "hebrew": "he", "hungarian": "hu", "indonesian": "id",
             "italian": "it", "korean": "ko", "latvian": "lv", "lithuanian": "lt", "maltese": "mt", "norwegian": "no", "polish": "pl",
             "portuguese": "pt", "romanian": "ro", "russian": "ru", "slovak": "sk", "slovenian": "sl", "spanish": "es", "swedish": "sv",
             "tagalog": "tl", "turkish": "tr", "ukrainian": "uk", "vietnamese": "vi"}
LANGUAGE_CODES |= ELSEWHERE
USUAL = ["hindi", "telugu", "english"]  # what is taken to be spoken unless a language of ELSEWHERE is heard
SURE = 0.5  # average likelihood at which such a language is believed


def clock(t: float) -> str:
    return f"{int(t // 3600):d}:{int(t % 3600 // 60):02d}:{int(t % 60):02d}" if t >= 3600 else f"{int(t // 60):02d}:{int(t % 60):02d}"


def marked(words: list[dict]) -> str:
    """The words as text, each run that only one reading has in *stars* (slanted where Markdown is shown)."""
    out = []
    for sure, run in itertools.groupby(words, key=lambda w: bool(w["support"])):
        said = " ".join(w["text"] for w in run)
        out.append(said if sure else f"*{said}*")
    return " ".join(out)


def other_readings(words: list[dict]) -> list[tuple[float, str, str]]:
    """(time, what is written, what another reading has there) for every place where two readings differ."""
    out, i = [], 0
    while i < len(words):
        if "other" not in words[i]:
            i += 1
            continue
        j = next((k for k in range(i + 1, len(words)) if words[k]["support"] or "other" in words[k]), len(words))
        out.append((words[i]["start"], " ".join(w["text"] for w in words[i:j]), words[i]["other"]))
        i = j
    return out


def with_sounds(words: list[dict], found: list[dict], near: float = 2.0) -> list[dict]:
    """The words with each sound that is not speech in its place, as an item that reads '[laughs]' (or '[music, 40 s]'
    when it is long). It goes to the 'speaker' it came with (whose voice the speaker model hears in it), stays inside
    the turn of one who speaks within `near` seconds on both sides of it, and is else nobody's."""
    out, i = [], 0
    for sound in found:
        while i < len(words) and words[i]["start"] < sound["start"]:
            out.append(words[i])
            i += 1
        before = words[i - 1].get("speaker") if i and sound["start"] - words[i - 1]["end"] <= near else None
        after = words[i].get("speaker") if i < len(words) and words[i]["start"] - sound["start"] <= near else None
        voice = sound.get("speaker")
        length = sound["end"] - sound["start"]
        out.append({"text": f"[{sound['sound']}, {length:.0f} s]" if length >= page.LONG_SOUND else f"[{sound['sound']}]", "start": sound["start"],
                    "end": min(sound["end"], sound["start"] + 2.0), "support": 1, "speaker": before if voice is None and before == after else voice, "sound": True, "seconds": length})
    return out + words[i:]


def render_markdown(shown: list[dict], turns: list[dict], checks: list[dict], title: str, receipt: dict, second: list[dict], draft: bool = False) -> str:
    """The transcript as text: who said what and when, then what to check and what the other readings have. Only the
    parts that exist are named at the top. `shown`: words and sounds (with_sounds); `turns`, `checks`: page.lines and
    page.spots of them; `second`: the second engines with their words on the transcript's own timeline."""
    said = [w for w in shown if "sound" not in w]
    others, open_ones = other_readings(said), receipt["not_settled"]
    below = [name for name, there in (("places to check by ear", checks), ("stretches that come out differently every time", open_ones), ("the other readings", others)) if there]
    lines = [f"# {title}", ""]
    if draft:
        lines += ["**Draft.** The final text replaces this file when the run is done.", ""]
    if said:
        lines += [f"{receipt['confirmed_share']:.0%} of the words were heard by more than one engine or decode; *words like these* by only one."
                  + (" Made with --quick, without the main engine." if receipt.get("quick") else "")
                  + (f" After the talk: {', '.join(below)}." if below else ""), ""]
    else:
        lines += ["No talk was found.", ""]
    if any("mood" in t and t["mood"] for t in turns) or any("sound" in w for w in shown):
        lines += ["Sounds in [brackets] and feelings (sounds happy) are guesses from the audio: about one sound in five is wrong, feelings more often.", ""]
    if receipt["left_out"]:
        lines += ["**Not in this transcript:** " + "; ".join(receipt["left_out"]) + ".", ""]
    if not said and not open_ones and any(engine["words"] for engine in second):
        lines += ["What single engines made of it, most likely wrong: " + " / ".join(" ".join(w["text"] for w in engine["words"]) for engine in second if engine["words"]), ""]
    for turn in turns:
        if "note" in turn:
            lines += [f"[{clock(turn['start'])}] [{turn['note']}]", ""]
            continue
        words = [{"text": text, "support": state != 1} for text, _, state, _ in turn["words"]]
        lines += [f"**[{clock(turn['start'])}] {turn['name']}{f' (sounds {turn["mood"]})' if turn['mood'] else ''}:** {marked(words)}", ""]
    if checks:
        lines += ["## Check these by ear", "", *(f"- **{clock(c['start'])}** {c['text']} ({c['why']})" for c in checks), ""]
    if open_ones:
        lines += ["## Come out differently every time", "", f"Below each stretch: what a second engine ({receipt['second_engine']}) heard there.", ""]
        for span in open_ones:
            a, b = (seconds(x) for x in span.split("-"))
            there = [w for w in said if a <= w["start"] < b]
            heard = max(([w for w in engine["words"] if a <= w["start"] < b] for engine in second), key=lambda ws: pipeline.shared(ws, there), default=[])
            lines += [f"- **{span}** {' '.join(w['text'] for w in heard) or '(nothing)'}"]
        lines += [""]
    if others:
        lines += ["## Other readings", "", "What is written, then what another decode heard there.", "", *(f"- {clock(at)} {ours} / {theirs}" for at, ours, theirs in others), ""]
    return "\n".join(lines)


def render_srt(words: list[dict], names: dict[int, str]) -> str:
    cues = []

    def stamp(t):
        return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{int(t % 60):02d},{int(t % 1 * 1000):03d}"
    for turn in speakers.turns(words):
        for i in range(0, len(turn["words"]), 14):
            chunk = turn["words"][i:i + 14]
            who = names.get(turn["speaker"]) or ("" if turn["speaker"] is None else f"S{turn['speaker']}")
            cues.append((chunk[0]["start"], chunk[-1]["end"], (who + ": " if who else "") + " ".join(w["text"] for w in chunk)))
    cues.sort(key=lambda cue: cue[0])  # two voices at once are written one after the other
    return "\n".join(f"{n}\n{stamp(a)} --> {stamp(b)}\n{line}\n" for n, (a, b, line) in enumerate(cues, 1))


def talk_windows(activity: np.ndarray | None, stride: float, duration: float, count: int = 6, length: float = 30.0) -> list[tuple[float, float]]:
    """`count` stretches of `length` seconds spread over the recording, each where most is said."""
    if duration <= count * length:
        return [(float(a), min(duration, float(a) + length)) for a in np.arange(0.0, max(duration - 1.0, 1.0), length)]
    out = []
    for k in range(count):
        grid = np.arange(k * duration / count, (k + 1) * duration / count - length + 0.1, 10.0)
        a = float(max(grid, key=lambda t: pipeline.speech_seconds(activity, stride, t, t + length)))
        out.append((a, a + length))
    return out


def recognised(shares: dict[str, float]) -> list[str]:
    """The languages to transcribe, from how likely each is: the usual three, or one from elsewhere and English."""
    top = max(shares, key=shares.get, default="")
    named = [name for name, code in ELSEWHERE.items() if code == top and shares[top] >= SURE]
    return [*named, "english"] if named else USUAL


def unexpected(shares: dict[str, float]) -> str | None:
    """The code of a clearly heard language that recognised() does not act on."""
    top = max(shares, key=shares.get, default="")
    known = {LANGUAGE_CODES[name] for name in [*USUAL, *ELSEWHERE]}
    return top if top and top not in known and shares[top] >= SURE else None


def sample_windows(words: list[dict], duration: float, count: int = 4, length: float = 45.0) -> list[tuple[float, float]]:
    """`count` stretches spread over the recording, each where the first decode has the most words."""
    if duration <= count * length:
        return [(0.0, duration)]
    starts, out = np.array([w["start"] for w in words], dtype=float), []
    for k in range(count):
        grid = np.arange(k * duration / count, (k + 1) * duration / count - length + 0.1, 15.0)
        a = float(grid[int(np.argmax([((starts >= t) & (starts < t + length)).sum() for t in grid]))])
        out.append((a, a + length))
    return out


def fitting(shared: dict[str, list[int]]) -> list[str]:
    """Which second engines to run, by language: the one that shares the most words with the first decode over the
    samples, then any other that is the best on some sample and clearly ahead of it there (a recording in two
    parts), or that shares at least ALSO as many words as the best overall. On the mixed Hindi and Telugu test file
    Whisper in Telugu shared 0.6-0.7 as many as the Hindi-tuned engine and, run as well, lowered word error from
    32.1% to 30.7% (noisy copy 37.4% to 37.1%); Whisper in English shared 0.4 and is wrong for such talk."""
    ranked = sorted(shared, key=lambda language: -sum(shared[language]))
    wins = {x for x in ranked[1:] if sum(shared[x]) >= ALSO * sum(shared[ranked[0]])}
    for n, usual in enumerate(shared[ranked[0]]):
        top = max(shared, key=lambda language: shared[language][n])
        if shared[top][n] > CLEARLY * usual and shared[top][n] >= MIN_SHARED:
            wins.add(top)
    return ranked[:1] + [x for x in ranked[1:] if x in wins]


def second_engines(languages: list[str], wav: Path, words: list[dict], duration: float) -> dict:
    """The second engines for this recording, the best first. Each named language has an engine that fits it; a few
    samples are given to each, and `fitting` keeps the ones that share the most words with the first decode: one,
    or two when the recording is Hindi in one part and Telugu in another.
    Neither the script of the first decode nor a language detector can make this choice: the first engine sometimes
    writes Hindi or Telugu in Latin letters, and Whisper's detector calls Hindi full of English words English."""
    choices = {language: (HINGLISH, "en") if code == "hi" else (WHISPER, code) for language in languages if (code := LANGUAGE_CODES.get(language))}
    choices = choices or {"english": (WHISPER, "en")}
    shared, kept = {}, list(choices)
    if len(choices) > 1:
        windows = sample_windows(words, duration)
        for language, (model, code) in choices.items():
            heard = second_opinion(model, code, wav, windows, quick=True)
            shared[language] = [pipeline.shared(got, [w for w in words if a - 10 <= w["start"] < b + 10]) for got, (a, b) in zip(heard, windows)]
        kept = fitting(shared)
    print("second engine: " + ", ".join(f"{choices[x][0].split('/')[-1]} ({x})" for x in kept)
          + (f"; words shared with the first decode on each sample: {shared}" if shared else ""), flush=True)
    return {"shared_on_samples": shared,
            "engines": [{"engine": choices[x][0], "language": x, "words": second_opinion(*choices[x], wav, [(0.0, duration)])[0]} for x in kept]}


def claim(work: Path, src: Path, languages: list[str], terms: list[str], names: dict[int, str] = {}) -> dict:
    """Tie the work folder to one recording and its settings; returns its record ({'seconds': spent so far, ...}).
    Another recording is refused: its cached audio and decodes would be taken for this one's. The same recording
    with other languages or terms keeps its audio and speakers and loses its decodes, which depend on both."""
    with src.open("rb") as handle:
        now = {"source": src.name, "path": str(src.resolve()), "names": names, "sha256": hashlib.file_digest(handle, "sha256").hexdigest(), "languages": languages, "terms": terms, "seconds": 0}
    record = work / "run.json"
    if record.exists():
        was = json.loads(record.read_text())
        if was["sha256"] != now["sha256"]:
            sys.exit(f"{work.parent} holds the work of another recording ({was['source']}). Give --out another folder, or delete that one.")
        if (was["languages"], was["terms"]) == (languages, terms):
            now["seconds"] = was["seconds"]
        else:
            for stale in [*work.glob("decode_*.json"), work / "second_engine.json", work / "sravaani.json", work / "voices_sravaani.json", *work.glob("tracks_*.json"), *work.glob("bodhan*.json"), work / "english.json"]:
                stale.unlink(missing_ok=True)
            print("languages or terms changed since the last run: decoding again (audio and speakers are kept)")
    elif work.exists() and any(work.iterdir()):
        print(f"{work} was made before work folders were tied to a recording: taken as the work of {src.name}")
    work.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(now, ensure_ascii=False, indent=1))
    return now


def transcribe(args) -> Path:
    """Audio in, transcript out. The helper engines first, each in a process that ends before the main model loads; then
    a decode of the whole file (two in a noisy room), then more decodes only of the stretches that still do not confirm
    each other, until they do or a stretch has had MAX_DECODES. Every step is cached in work/, so a re-run (to name speakers, say)
    decodes nothing again."""
    src = Path(args.file).expanduser()
    out = Path(args.out).expanduser() if args.out else src.parent / f"{src.stem}.mixscribe"
    work = out / "work"
    was = json.loads((work / "run.json").read_text()) if (work / "run.json").exists() else {}
    asked = args.languages.split(",") if args.languages else was.get("languages", ["auto"])  # naming speakers later keeps the languages and terms
    languages = [x.strip().lower() for x in asked if x.strip()]
    terms = [x.strip() for x in args.terms.split(",") if x.strip()] if args.terms is not None else was.get("terms", [])
    if not src.is_file():
        sys.exit(f"no such file: {src}")
    if languages != ["auto"] and (not languages or set(languages) - set(LANGUAGE_CODES)):
        sys.exit(f"--languages takes any of: {', '.join(LANGUAGE_CODES)} (got: {args.languages})")
    try:
        names = {int(k): v for k, v in (pair.split("=") for pair in args.names.split(","))} if args.names else {int(k): v for k, v in (was["names"] if "names" in was else page.names_in(out / "transcript.html")).items()}
    except ValueError:
        sys.exit('--names takes pairs like "0=Asha,1=Me"')
    if not work.exists() and (args.full or args.english or not {"auto", *USUAL} >= set(languages)) and not small.there(NEMOTRON):
        sys.exit("That needs the 30B model, which is not on this computer. To fetch it (27 GB), run: mixscribe setup --full")
    t0 = time.time()

    run = claim(work, src, languages, terms, names)
    # Engines are started before their turn, each loads its model while the one before is at work. One that is not needed after all ends with its Helper
    language_file = work / "language.json"
    listener = Helper("engines", "languages") if languages == ["auto"] and not language_file.exists() and small.there(WHISPER) else None
    unread = not any((work / name).exists() for name in ("sravaani.json", "tracks_sravaani.json"))
    sravaani = [Helper("sravaani")] if unread and (languages == ["auto"] or set(languages) & set(WRITTEN_IN)) else []
    wavs = audio.prepare(src, work, ["raw"])
    samples = {name: audio.load(path) for name, path in wavs.items()}
    if len(samples["raw"]) < audio.SR:
        sys.exit(f"{src.name}: less than a second of audio")
    threading.Thread(target=page.small_copy, args=(wavs["raw"],), daemon=True).start()  # made by the time the page needs it
    left_out = []  # what the reader of the transcript has to know is missing from it

    def not_words():
        cache = work / "sounds.json"
        try:
            return json.loads(cache.read_text()) if cache.exists() else sounds.heard(wavs["raw"], cache)
        except RuntimeError as failed:
            print(f"sounds left out: {failed}", flush=True)
            left_out.append("sounds that are not words (their model could not run)")
            return []

    found = concurrent.futures.ThreadPoolExecutor(1).submit(not_words)
    gain = work / "gain_db.txt"
    levels = {**audio.level_report(samples["raw"]), "gain_db": float(gain.read_text()) if gain.exists() else 0.0}
    duration = levels["seconds"]
    print(f"{src.name}: {clock(duration)}, speech {levels['speech_minus_floor_db']} dB over the noise floor"
          + (f", a very quiet recording: lifted {levels['gain_db']:.0f} dB" if levels["gain_db"] > 15 else ""))
    noisy = levels["speech_minus_floor_db"] < audio.NOISY_DB
    plans = pipeline.NOISY_PASS_PLANS if noisy else pipeline.PASS_PLANS
    # Naming the speakers of a quick transcript, or correcting it, stays quick; an earlier full run is not thrown away for less
    decoded = any(work.glob("decode_*.json"))
    again = bool(args.names) or args.again
    quick = (args.quick or again and was.get("quick", False)) and not decoded

    diar_file = work / "speakers.npz"
    if args.no_speakers:
        diar = None
    elif diar_file.exists():
        diar = dict(np.load(diar_file, allow_pickle=False))
        diar = {"stride": float(diar["stride"]), "probs": diar["probs"]}
    else:
        diar = speakers.diarize(wavs["raw"])
        np.savez(diar_file, stride=diar["stride"], probs=diar["probs"])
        print(f"speakers: {diar['talk_seconds']} seconds of talk each")
    if diar is not None and not (diar["probs"] > 0.5).any():
        diar = None  # the speaker model found nobody: plan as if there were no speaker model, or no stretch would ever get more work
    activity = (diar["probs"] > 0.5).any(1) if diar else None
    stride = diar["stride"] if diar else 0.01

    apart_file = work / "voices.wav"

    def taken_apart():
        """Both voices of every stretch where two talk at once, for SraVaani and Bodhan to read."""
        if not (diar and voices.overlaps(diar["probs"], stride)):
            return []
        if apart_file.with_suffix(".json").exists() or not any(work.glob("bodhan*.json")):  # else Bodhan has read this recording without them
            try:
                return voices.apart(wavs["raw"], diar_file, apart_file)
            except RuntimeError as failed:
                print(f"voices not taken apart: {failed}", flush=True)
        left_out.append("the quieter voice in places where two talk at once: they were not taken apart (mixscribe setup, then a run "
                        "into a new --out folder, does it)")
        return []

    tracks_wav = work / "tracks.wav"

    def tracks_file(runs=None) -> list[dict]:
        """Every person's own track, for the engines that read them one by one."""
        rows = apart.result()
        return tracks.write(*tracks.cut(samples["raw"], diar["probs"], stride, rows, audio.load(apart_file) if rows else None, runs), tracks_wav)

    def clear_tracks() -> None:
        for made in (tracks_wav, tracks_wav.with_suffix(".json")):  # as long as the recording, and made again in a second
            made.unlink(missing_ok=True)

    def tracks_heard():
        """SraVaani on the tracks: (their rows, its process). It does not wait for the language check: whenever that finds one it cannot
        write, this whole way is left."""
        rows = tracks_file()
        return rows, (sravaani.pop() if sravaani else Helper("sravaani")).tell([str(tracks_wav), written_in(USUAL if languages == ["auto"] else languages), [(row["at"], row["to"]) for row in rows]])

    def warn_of(code: str) -> None:
        other = next((name for name in LANGUAGE_CODES if LANGUAGE_CODES[name] == code), code)
        print(f"this sounds like {other}, which is not found by itself: the transcript may be wrong. "
              f"--languages takes any of: {', '.join(LANGUAGE_CODES)}; all but {', '.join(USUAL)} need mixscribe setup --full", flush=True)
        left_out.append(f"what is said in {other}: it was heard but not asked for, and the text may be wrong there (run again with --languages {other})")

    def written_in(languages: list[str]) -> dict[str, str]:
        return {lang: WRITTEN_IN[lang] for lang in read_as(languages) if lang in WRITTEN_IN}

    def read_as(languages: list[str]) -> list[str]:
        """English alone is read by the trained Hindi reader, which writes English in English letters."""
        return ["hindi", "english"] if languages == ["english"] and not args.full and not decoded and bodhan.trained_files(["hi"]) else languages

    def written_by(languages: list[str]) -> list[str]:
        # by language, not script: Marathi shares Hindi's script, and Bodhan's Hindi decoder is not a Marathi one
        return [LANGUAGE_CODES[lang] for lang in read_as(languages) if LANGUAGE_CODES.get(lang) in bodhan.BODHAN_WRITES]

    def all_by_bodhan(languages: list[str]) -> bool:
        return 0 < len(written_by(languages)) == len(written_in(languages))

    # Each in a process of its own, beside the language check and the sounds: they need nothing those find. One after the other, or they
    # together hold too much; the voices first, the readers wait for them.
    beside = concurrent.futures.ThreadPoolExecutor(1)
    apart = beside.submit(taken_apart)
    # The light way: every person's own track (each_alone), and never the main engine unless --full asks for it. A folder made
    # the other way stays as it is.
    light = not args.full and not decoded and not (again and was.get("quick")) and (languages == ["auto"] or all_by_bodhan(languages))
    early = beside.submit(tracks_heard) if light and diar and sravaani else None
    if languages == ["auto"]:
        if listener:
            language_file.write_text(json.dumps(language_shares(wavs["raw"], talk_windows(activity, stride, duration), listener)))
        shares = json.loads(language_file.read_text()) if language_file.exists() else {}  # without Whisper: the usual three
        languages = recognised(shares)
        print(f"languages: {', '.join(languages)}", flush=True)
        if other := unexpected(shares):
            warn_of(other)

    prompt, cuts = prompt_for(languages, terms), pipeline.block_cuts(duration, activity, stride)
    state = {"engine": None, "primers": [], "native": any(lang in WRITTEN_IN for lang in languages)}
    passes, memo = {}, {}

    def decode(name, variant, first, **more):
        cache = work / f"decode_{name}.json"
        if not cache.exists() and state["engine"] is None:
            state["engine"] = Nemotron()
        got = pipeline.run_pass(state["engine"], samples[variant], prompt, first, activity, stride,
                                primers=state["primers"], native=state["native"], cache=cache, **more)
        if not any(pipeline.repeats(got, old) for old in passes.values()):  # a short recording decodes the same way twice: one voter
            passes[name] = got

    def tell(step):
        print(f"[{clock(time.time() - t0)}] {step}", flush=True)

    def full(n):
        variant, first = plans[n]
        tell(f"decode {n + 1} of the whole recording ({variant} audio) ...")
        decode(f"{variant}@{first:.0f}", variant, first, primer_first=n % 2 == 1)

    indic = written_in(languages)
    native_cache = work / "sravaani.json"
    bodhan_codes = written_by(languages)
    light = light and all_by_bodhan(languages)
    if early and not light and not early.cancel():
        early.result()[1].dismiss()
        clear_tracks()
    if sravaani and not indic:
        sravaani.pop().dismiss()
    if noisy and not light:
        print("a noisy room: SraVaani and the third decode get a denoised copy", flush=True)
    if not decoded and not (work / "tracks_bodhan.json").exists():
        fixed, more = LIGHT_TIME if light else QUICK_TIME if quick else START_TIME
        fixed += SPLIT_TIME * sum(b - a + 2 * voices.PAD for a, b in voices.overlaps(diar["probs"], stride)) if light and diar else 0
        if system.MAC and GPU:
            print(f"ready in about {clock(fixed + duration * (more + ((QUICK_NOISE if quick else SECOND_DECODE) if noisy and not light else 0)))} on an M4 Max", flush=True)

    def opinion():
        nonlocal noisy, plans
        heard = wavs["raw"]
        if noisy:
            try:
                heard = denoise.denoised(heard, work / "dn.wav")
            except RuntimeError as failed:
                print(f"noise filter left out: {failed}", flush=True)
                left_out.append("the noise filter (its model could not run)")
                noisy, plans = False, pipeline.PASS_PLANS
        if native_cache.exists():
            return json.loads(native_cache.read_text())
        if not indic:
            return []
        try:
            said = native_opinion(heard, indic, helper=sravaani.pop() if sravaani else None)
        except RuntimeError as failed:
            print(f"SraVaani left out: {failed}", flush=True)
            left_out.append("SraVaani, which times the words of Hindi and Telugu, could not run")
            return []
        tell("SraVaani has read it")
        native_cache.write_text(json.dumps(said, ensure_ascii=False))
        for stale in work.glob("decode_*.json"):  # made in a run where SraVaani failed: their lead-ins lacked its words
            stale.unlink()
        return said

    def untimed(runs):
        cache = work / ("bodhan_by_language.json" if runs else "bodhan.json")
        if cache.exists():
            said = json.loads(cache.read_text())
            said = said if isinstance(said, dict) else {"words": said, "second": []}  # one reading, in a folder made before 25 Dec 2026
            if said.get("trained", {}) != bodhan.trained_files(bodhan_codes):
                print("this folder keeps Bodhan's earlier reading, made with other trained files than those in place now: "
                      "a new --out folder reads the recording again", flush=True)
        elif not bodhan_codes:
            return {"words": [], "second": []}
        else:
            try:
                said = bodhan.words(wavs["raw"], bodhan_codes, cache, runs, apart_file if apart.result() else None)
            except RuntimeError as failed:
                print(f"Bodhan left out: {failed}", flush=True)
                left_out.append("Bodhan, the best writer of Hindi and Telugu, could not run")
                return {"words": [], "second": []}
            tell("Bodhan has read it")
        for name, why in said.get("failed", {}).items():
            print(f"trained file {name} left out: {why}", flush=True)
            left_out.append(f"what our own training adds ({name} could not be used)")
        return said

    share = lambda words: sum(script_of(w["text"]) in INDIC_SCRIPTS for w in words) / max(len(words), 1)

    def said_at_once(rows, texts):
        """What SraVaani and Bodhan both heard in each of those voices (voices.read)."""
        cache = work / "voices_sravaani.json"
        if not rows or len(texts) != len(rows):
            return []
        try:
            if not cache.exists():
                cache.write_text(json.dumps(native_opinion(apart_file, indic, [(row["at"], row["to"]) for row in rows]), ensure_ascii=False))
        except RuntimeError as failed:
            print(f"voices taken apart but not read: {failed}", flush=True)
            left_out.append("the quieter voice in places where two talk at once: SraVaani could not read them")
            return []
        return voices.read(rows, json.loads(cache.read_text()), texts)

    def write(words, blocks, timed, todo, found, moods=(), draft=False, english=None):
        """The transcript files for one vote; returns its receipt. The draft writes only what is read: transcript.json
        and the subtitles are there once the text is final."""
        words = dictionary.fixed(words, *dictionary.fixes(out))
        second = [{"engine": name, "words": timed[name]["words"]} for name in timed if timed[name].get("witness")]
        voted = [b["agreement"] for b in blocks if b["voters"] >= 2 and b["speech"] >= 3]  # a silent block agrees with everything
        receipt = {
            "file": src.name, "seconds": duration, "levels": levels, "denoised": noisy, "bodhan": "bodhan" in timed, "trained": {name: which for name, which in by_bodhan.get("trained", {}).items() if name not in by_bodhan.get("failed", {})}, "languages": languages, "terms": terms, "decodes": list(timed), "quick": quick,
            "second_engine": ", ".join(e["engine"] for e in second), "words": len(words), "words_by_script": dict(collections.Counter(script_of(w["text"]) for w in words)),
            "mean_agreement": round(float(np.mean(voted)), 3) if voted else None,
            "confirmed_share": round(sum(1 for w in words if w["support"]) / max(len(words), 1), 3),
            "coverage": pipeline.coverage(words, activity, stride),
            "speech_but_few_words": [f"{clock(a)}-{clock(b)}" for a, b in sorted(pipeline.thin(blocks) + pipeline.holes(words, activity, stride))],
            "most_decodes": max(b["voters"] for b in blocks) if blocks else 0,
            "not_settled": [f"{clock(a)}-{clock(b)}" for a, b in todo],
            "second_readings": sum(1 for w in words if "other" in w),
            "sounds": dict(collections.Counter(s["sound"] for s in found)), "left_out": left_out,
            "numbers_to_check": [{"at": clock(w["start"]), "text": w["text"], "confirmed_by": w["support"]} for w in pipeline.numbers(words)],
            "wall_seconds": run["seconds"] + (round(time.time() - t0) if draft else 0),
        }
        if diar:
            found = [{**s, "speaker": speakers.voice_at(diar, s["start"], s["end"]) if s["sound"] in sounds.PERSON else None} for s in found]
        shown = with_sounds(words, found)
        turns, checks = page.lines(shown, names, moods), page.spots(shown, receipt, seconds)
        facts = f"{clock(duration)} long, {len(words)} words, {receipt['confirmed_share']:.0%} heard by more than one engine or decode" + (", made with --quick" if quick else "")
        missing = [f"Not in this transcript: {'; '.join(dict.fromkeys(left_out))}."] if left_out else []
        (out / "transcript.html").write_text(page.render(turns, checks, src.stem, facts, missing, duration, wavs["raw"], draft, out.name))
        (out / "transcript.md").write_text(render_markdown(shown, turns, checks, src.stem, receipt, second, draft))
        if not draft:
            (out / "transcript.srt").write_text(render_srt(shown, names))
            (out / "transcript.json").write_text(json.dumps({"receipt": receipt, "blocks": blocks, "words": words, "sounds": found, "feelings": moods, "second": second, "english": english}, ensure_ascii=False, indent=1))
        return receipt

    def translated():
        """The main engine's English translation, window by window."""
        cache = work / "english.json"
        if not cache.exists():
            state["engine"] = state["engine"] or Nemotron()
            rows = []
            for a, b in pipeline.plan_windows(duration):
                text = state["engine"].transcribe(samples["raw"][int(a * audio.SR):int(b * audio.SR)], TRANSLATE, timestamps=False)["text"]
                rows.append({"start": a, "end": b, "text": text})
            cache.write_text(json.dumps(rows, ensure_ascii=False))
        return json.loads(cache.read_text())

    feelings_file, feeler = work / "feelings.json", []

    def finish(words, blocks, timed, todo, english=None):
        """How the speakers sound, and the files."""
        state["engine"] = None  # the main model has done its work: its memory is free for the next one
        mx.clear_cache()
        tell("listening to how the speakers sound")
        try:
            moods = feelings.judged(wavs["raw"], feelings.pieces(speakers.turns(words)), feelings_file, feeler.pop() if feeler else None)
        except RuntimeError as failed:
            print(f"feelings left out: {failed}", flush=True)
            left_out.append("how the speakers sound (its model could not run)")
            moods = []

        run["seconds"] += round(time.time() - t0)
        (work / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=1))
        receipt = write(words, blocks, timed, todo, found, moods, english=english)
        if english:
            (out / "english.md").write_text(f"# {src.stem}: machine translation, not checked\n\n" + "\n\n".join(f"**[{clock(r['start'])}]** {r['text']}" for r in english))
        print(json.dumps({k: receipt[k] for k in ("words", "confirmed_share", "mean_agreement", "coverage", "speech_but_few_words", "not_settled", "wall_seconds")}))
        print(f"transcript: {out / 'transcript.html'} (the same as text: transcript.md)")
        return out

    def draft(readings):
        """A first text to read while the main engine works: the vote over what is there now. Returns what finish takes."""
        early = pipeline.retime(readings)
        words, blocks = pipeline.consensus(early, pipeline.switch_borders(cuts, written_by_bodhan), activity, stride)
        if diar:
            speakers.assign(words, diar)
        words = pipeline.spelled(voices.woven(words, at_once), by_bodhan.get("spelling", []))
        write(words, blocks, early, [], found, draft=True)
        tell(f"a draft to read now: {out / 'transcript.html'}")
        return words, blocks, early, []

    def each_alone():
        """Every person's own track read by itself (tracks): (words, block rows, readings), or None where that cannot be done:
        then the engines read the whole room."""
        codes = bodhan_codes
        heard_file, said_file = work / "tracks_sravaani.json", work / "tracks_bodhan.json"
        reader = [] if said_file.exists() else [beside.submit(bodhan.tracks_reader, codes, list(dict.fromkeys(terms + dictionary.expected())))]
        try:
            if not heard_file.exists():
                rows, reads = early.result() if early else tracks_heard()
                said = reads.answer()
                heard_file.write_text(json.dumps(tracks.placed(rows, said), ensure_ascii=False))
                tell("SraVaani has read every person's track")
            heard = json.loads(heard_file.read_text())
            if not said_file.exists():
                rows = tracks_file(tracks.languages(heard, codes) if len(codes) > 1 else None)
                if not feelings_file.exists():
                    feeler.append(Helper("feelings"))
                read, told, engine = {}, set(), neural.proven(feelings.ENGINE)

                def ended(clip: int, text: str) -> None:
                    """A turn that nothing unread can change goes to the feelings model now, beside Bodhan and not after it."""
                    if feeler and engine:
                        read[clip] = tracks.row_words(rows[clip], text, heard)
                        new = [stretch for stretch in feelings.pieces(tracks.settled(rows, read)) if tuple(stretch) not in told]
                        if new:
                            told.update(map(tuple, new))
                            feelings.soon(feeler[0], wavs["raw"], new)

                said = bodhan.tracks_read(tracks_wav, reader.pop().result(), ended)
                said_file.write_text(json.dumps(said | {"rows": rows}, ensure_ascii=False))
                tell("Bodhan has read every person's track")
        except RuntimeError as failed:
            print(f"people's own tracks left out: {failed}", flush=True)
            for unused in reader:
                unused.result().dismiss()
            return None
        finally:
            clear_tracks()
        said = json.loads(said_file.read_text())
        if said["trained"] != bodhan.trained_files(codes):
            print("this folder keeps an earlier reading, made with other trained files than those in place now: a new --out folder reads the recording again", flush=True)
        if said["failed"]:
            print(f"people's own tracks left out: {said['failed']}", flush=True)
            return None
        if said.get("other"):
            warn_of(said["other"])
        words = tracks.woven(said["rows"], said["texts"], heard)
        for w in words:  # who else talks then
            now = diar["probs"][int(w["start"] / stride):max(int(w["start"] / stride) + 1, int(w["end"] / stride))]
            w["overlap"] = bool(len(now) and ((now.mean(0) > 0.5).sum() >= 2))
        return words, tracks.blocks(words, cuts, activity, stride), {"bodhan": {"words": words}, "sravaani": {"words": heard, "witness": True}}, said["trained"]

    by_bodhan, by_track = {}, None
    if light and diar:
        by_track = each_alone()
    found = found.result()
    if by_track:
        words, blocks, timed, trained = by_track
        by_bodhan = {"trained": trained}
        return finish(words, blocks, timed, [], translated() if args.english else None)
    if light:
        print("read as one room, without the main engine (--full adds it)", flush=True)
        quick = True

    with concurrent.futures.ThreadPoolExecutor(1) as pool:  # all have left memory before the main engine (20 GB) loads
        alone = pool.submit(untimed, []) if len(bodhan_codes) == 1 else None
        native = opinion()
        # Bodhan takes one language per window: it is told where SraVaani heard the talk change between the two it writes
        runs = script_runs(native) if len(bodhan_codes) > 1 else []
        runs = runs if len({code for _, code in runs}) > 1 and all(code in bodhan_codes for _, code in runs) else []
        by_bodhan = alone.result() if alone else untimed(runs)
    written_by_bodhan = by_bodhan["words"]
    at_once = said_at_once(apart.result() if bodhan_codes else [], by_bodhan.get("apart", []))
    helpers = {}
    if native:
        helpers["sravaani"] = {"words": native, "spans": [[0.0, duration]], "witness": True, "writes": SRAVAANI_WRITES}
    if written_by_bodhan:
        helpers["bodhan"] = {"words": written_by_bodhan, "spans": [[0.0, duration]], "witness": True, "untimed": True,
                             "writes": bodhan.BODHAN_WRITES}
    if by_bodhan["second"]:
        helpers["bodhan 2"] = {"words": by_bodhan["second"], "spans": [[0.0, duration]], "witness": True, "untimed": True, "second": True}
    waits = not any(work.glob("decode_*.json"))  # else this run only writes an earlier one's result again, in seconds
    if light and not helpers:
        sys.exit("Neither SraVaani nor Bodhan could run (see above). --full reads the recording with the main engine, which needs about 30 GB of free memory")
    if waits and (light or written_by_bodhan and share(native) >= ENGLISH_TALK):  # the two alone come within a point of the full vote
        first_text = draft(helpers)
        waits = False
        if quick:
            if args.english:
                left_out.append("the English translation: the main engine makes it, and --quick leaves that out")
            run["quick"] = True
            return finish(*first_text)
    elif quick:
        print("--quick is for Hindi and Telugu talk: this recording gets the full run", flush=True)
        quick = False
    samples["hp"] = audio.load(audio.prepare(src, work, ["raw", "hp"])["hp"])
    full(0)
    if noisy:
        samples["dn"] = audio.load(work / "dn.wav")
    first = passes[next(iter(passes))]["words"]
    # A first decode with next to no Indic script is English talk, or Indic talk the engine wrote in Latin letters, which
    # it then keeps doing when its own Latin lines are fed back as lead-ins (seen on the test file, 18 Dec 2026).
    # SraVaani writes Indic talk in its script and only English in Latin letters, so it tells the two apart and gives
    # the lead-ins in the right script.
    written, spoken = share(first) >= 0.05, share(native) >= SPOKEN_NATIVE
    state["native"] = state["native"] and (written or spoken)
    state["primers"] = pipeline.primers(first if written or not spoken else native, duration, state["native"])
    if state["native"] and not written:
        print(f"the first decode came out in Latin letters but SraVaani hears {share(native):.0%} Indic words: "
              "later decodes start from its lines", flush=True)
    if written_by_bodhan and native and not written and share(native) < ENGLISH_TALK:  # without SraVaani's words nobody can tell
        print("English talk: Bodhan, which would write it in Indian letters, is left out", flush=True)
        written_by_bodhan, at_once, by_bodhan = [], [], by_bodhan | {"spelling": []}
        helpers = {name: said for name, said in helpers.items() if not name.startswith("bodhan")}
    if waits:
        draft(passes | helpers)
    if noisy:
        full(1)
    cuts = pipeline.switch_borders(cuts, written_by_bodhan)
    # Beside Bodhan the Whispers changed nothing (tuning recordings, 22 Dec 2026: Telugu WER +0.1, Hindi 0.0 without them)
    if not written_by_bodhan or len(bodhan_codes) < len(indic):  # Tamil beside Hindi, say: Bodhan writes only the Hindi
        cache = work / "second_engine.json"
        second = json.loads(cache.read_text()) if cache.exists() else None
        if not isinstance(second, dict):  # also redoes a cache written before the engine was picked by agreement
            second = second_engines(languages, wavs["raw"], first, duration)
            cache.write_text(json.dumps(second, ensure_ascii=False))
        for n, engine in enumerate(second["engines"]):
            passes["whisper" + (f" {n + 1}" if n else "")] = {"words": engine["words"], "spans": [[0.0, duration]], "witness": True}
    passes |= helpers
    if not noisy and (work / f"decode_{plans[1][0]}@{plans[1][1]:.0f}.json").exists():  # a run made again: the same readings in the same order
        full(1)

    fulls = 2 if noisy or f"{plans[1][0]}@{plans[1][1]:.0f}" in passes else 1
    for n in range(fulls, pipeline.MAX_DECODES + 1):  # n: decodes a stretch in doubt has had
        timed = pipeline.retime(passes, memo)
        words, blocks = pipeline.consensus(timed, cuts, activity, stride)
        todo = pipeline.doubtful(words, blocks, activity, stride) if n == 1 else pipeline.unsettled(blocks)
        if not todo or n == pipeline.MAX_DECODES:
            break
        tell(f"{sum(b - a for a, b in todo) / 60:.1f} min in {len(todo)} stretches not settled yet: decoding them again")
        windows = [(a, min(b, duration)) for a, b in pipeline.repair_windows(todo, pipeline.REPAIR_CONTEXT[(n - 2) % len(pipeline.REPAIR_CONTEXT)])]
        if sum(b - a for a, b in windows) > pipeline.MOSTLY * duration and fulls < len(plans):
            full(fulls)
            fulls += 1
            continue
        variant = ("raw", "hp")[n % 2]
        for a, b in windows:
            lead = [w for w in words if a - pipeline.LEAD <= w["start"] < a]
            decode(f"{variant}@{a:.0f}-{b:.0f}", variant, pipeline.WINDOW, start=a, end=b, primer_first=n % 2 == 0,
                   lead=lead if len(lead) >= pipeline.MIN_LEAD_WORDS else ())
    if diar:
        speakers.assign(words, diar)
    words = pipeline.spelled(voices.woven(words, at_once), by_bodhan.get("spelling", []))

    return finish(words, blocks, timed, todo, translated() if args.english else None)


def seconds(stamp: str) -> float:
    total = 0.0
    for part in stamp.strip().split(":"):
        total = total * 60 + float(part)
    return total


def focus_plans(start: float, variants: list[str], decodes: int) -> list[tuple[str, float]]:
    """(audio variant, where the decode starts) for each extra decode: every variant from four distances before the
    passage. Near the start of a recording several of those begin at 0 s and would be one decode made twice, so
    each pair is listed once."""
    plans = []
    for before in (110.0, 80.0, 140.0, 50.0):
        for variant in variants:
            if (plan := (variant, max(0.0, start - before))) not in plans:
                plans.append(plan)
    return plans[:decodes]


def focus(args) -> Path:
    """Decode one passage several more times, each with different audio and a different amount of talk before it,
    and show where the decodes agree. For the lines that matter: a number, a promise, a name."""
    out = Path(args.folder).expanduser()
    if not (out / "transcript.json").exists():
        sys.exit(f"{out} is not the output folder of a finished run")
    doc = json.loads((out / "transcript.json").read_text())
    try:
        start, end = (seconds(x) for x in args.span.split("-"))
    except ValueError:
        sys.exit("give the passage as mm:ss-mm:ss")
    duration = doc["receipt"]["seconds"]
    if not 0 <= start < end <= duration + 1:
        sys.exit(f"{args.span} is not inside the recording, which is {clock(duration)} long")
    raw, hp = out / "work" / "raw.wav", out / "work" / "hp.wav"
    if not hp.exists():  # the light way does without it
        audio.write(audio.decode(raw, audio.FILTERS["hp"]), hp)
    samples = {path.stem: audio.load(path) for path in (raw.with_name("dn.wav"), hp, raw) if path.exists()}
    prompt, engine, reads = prompt_for(doc["receipt"]["languages"], doc["receipt"].get("terms")), Nemotron(), {}
    for variant, a in focus_plans(start, sorted(samples), args.decodes):
        lead = [w for w in doc["words"] if a - pipeline.LEAD <= w["start"] < a]
        got = pipeline.run_pass(engine, samples[variant], prompt, pipeline.WINDOW, None, 0.01, start=a, end=min(duration, end + 15.0),
                                lead=lead if len(lead) >= pipeline.MIN_LEAD_WORDS else (), log=lambda _: None)
        reads[f"{variant}, {start - a:.0f} s of talk before"] = got
    timed = {name: [w for w in read["words"] if start <= w["start"] < end] for name, read in pipeline.retime(reads).items()}
    words, _ = pipeline.consensus({name: {"words": said, "spans": [[start, end]]} for name, said in timed.items()}, [start, end])
    second = doc["second"] if "second" in doc else json.loads((out / "work" / "second_engine.json").read_text())["engines"]
    lines = [f"# {clock(start)} to {clock(end)}: {len(reads)} more decodes", "",
             "The decode that agrees most with the others. The number after a word is how many of the other decodes have it.", "",
             " ".join(f"{w['text']}[{w['support']}]" for w in words), "",
             *(f"Second engine ({e['engine'].split('/')[-1]}): " + " ".join(w["text"] for w in e["words"] if start <= w["start"] < end) for e in second), "",
             "Each decode:", ""]
    lines += [f"- **{name}:** {' '.join(w['text'] for w in said)}" for name, said in timed.items()]
    path = out / f"focus_{int(start):04d}_{int(end):04d}.md"
    path.write_text("\n".join(lines))
    print("\n".join(lines))
    return path


def words_of_mine(entries: list[str]) -> None:
    """Adds to the dictionary, or shows it."""
    if any(entry.strip().startswith("=") or entry.strip().endswith("=") or " = " in entry and not all(dictionary.parsed(entry)[1:]) for entry in entries):
        sys.exit('a correction reads "wrong = right"')
    if any(dictionary.parsed(entry)[0] is not None for entry in entries):
        sys.exit("a time belongs to one recording: mixscribe fix <folder> takes it, the dictionary does not")
    for entry in dictionary.add(entries, dictionary.FILE):
        print(f"added: {entry}" + (' (as a word to expect; a correction has a space on both sides of the "=")' if "=" in entry and " = " not in entry else ""))
    known = dictionary.lines(dictionary.FILE)
    print("\n".join([*([] if entries else known), f"{len(known)} in your dictionary: {dictionary.FILE}"]))


def fix(args) -> None:
    """Puts words of a finished transcript right, and lets later recordings gain from it. No model runs."""
    if args.folder.startswith(PACKED):  # from the page on Windows, where every shell has quotes of its own
        args.folder, *args.entry = json.loads(base64.b64decode(args.folder.removeprefix(PACKED)))
    out = Path(args.folder).expanduser()
    if not (out / "transcript.json").exists():
        sys.exit(f"{out} is not the output folder of a finished run")
    if not args.entry or not all(all(dictionary.parsed(entry)[1:]) for entry in args.entry):
        sys.exit('a correction reads "wrong = right", or "03:12 wrong = right" for that one place')
    words = json.loads((out / "transcript.json").read_text())["words"]
    found = []
    for entry in args.entry:
        after = dictionary.fixed([{k: v for k, v in w.items() if k != "fixed"} for w in words], [dictionary.parsed(entry)])
        if any("fixed" in w for w in after):
            words = after  # the next one may put right what this one wrote
            found.append(entry)
        else:
            print(f"not found in this transcript, so nothing is changed for: {entry}")
    if not found:
        return
    run = json.loads((out / "work" / "run.json").read_text())
    src = next((path for path in (Path(run.get("path", "")), out.parent / run["source"]) if path.is_file()), None)
    if src is None:
        sys.exit(f"the recording {run['source']} is not where it was: put it next to {out} and try again")
    dictionary.add(found, out / dictionary.FIXES)
    transcribe(argparse.Namespace(file=str(src), out=str(out), languages=None, terms=None, names=None, quick=False, full=False, open=False, again=True,
                                  english=(out / "work" / "english.json").exists(), no_speakers=not (out / "work" / "speakers.npz").exists()))
    for entry in dictionary.add(dictionary.learned(found), dictionary.FILE):
        print(f"your dictionary has learned: {entry}")


@contextlib.contextmanager
def alone():
    """One run at a time on this computer: the next one waits here until the one before it is done or gone."""
    ONE_AT_A_TIME.parent.mkdir(parents=True, exist_ok=True)
    with ONE_AT_A_TIME.open("w") as held:
        if not system.held(held):
            print("another recording is being transcribed: this one waits for its turn", flush=True)
            while not system.held(held):
                time.sleep(0.5)
        yield


def recordings(given: list[str]) -> list[Path]:
    """The files to transcribe: those named, and of a folder every recording in it that has no finished transcript yet."""
    out = []
    for path in (Path(name).expanduser() for name in given):
        inside = sorted(x for x in path.iterdir() if x.suffix.lower() in RECORDINGS and not x.name.startswith(".")) if path.is_dir() else [path]
        out += [x for x in inside if not path.is_dir() or not (x.parent / f"{x.stem}.mixscribe" / "transcript.json").exists()]
    return list(dict.fromkeys(out))


def transcribe_all(args) -> None:
    """transcribe() for one file after the other. One that fails does not keep the others from their turn."""
    files, failed = recordings(args.file), []
    if not files:
        if args.open:
            system.tell("Nothing to transcribe", "Every recording there has its transcript.")
        sys.exit("nothing to do: every recording there has its transcript")
    if len(files) > 1 and (args.out or args.names):
        sys.exit("--out and --names are for one recording at a time")
    for n, file in enumerate(files, 1):
        if len(files) > 1:
            print(f"\n{n} of {len(files)}: {file.name}", flush=True)
        if args.open:
            system.tell("Transcribing", file.name if len(files) == 1 else f"{file.name} ({n} of {len(files)})")
        named = args.names and (Path(args.out or file.parent / f"{file.stem}.mixscribe").expanduser() / "transcript.json").exists()
        try:
            with contextlib.nullcontext() if named else alone():  # naming the speakers of a finished transcript runs no model
                out = transcribe(argparse.Namespace(**{**vars(args), "file": str(file)}))
        except (Exception, SystemExit) as error:
            if args.open:
                system.tell("Not transcribed", f"{file.name}: {error}"[:200])
            if len(files) == 1:
                raise
            print(f"{file.name} left out: {error}", flush=True)
            failed.append(file.name)
            continue
        if args.open:
            system.tell("Transcript ready", file.name)
            system.show(out / "transcript.html")
    if failed:
        sys.exit(f"without a transcript: {', '.join(failed)}")


def main() -> None:
    system.in_utf8()
    parser = argparse.ArgumentParser(prog="mixscribe", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup", help="once, after the install: says what is missing and fetches the models")
    s.add_argument("--full", action="store_true", help="the 30B model as well (27 GB more; needs a Mac with 64 GB of memory)")
    s.add_argument("--neural", action="store_true", help="on a Mac, the feelings model for the Neural Engine too: 1.1 GB for two seconds a recording")
    t = sub.add_parser("transcribe", help="transcribe recordings (the default: `mixscribe call.m4a`)")
    t.add_argument("file", nargs="+", help="recordings, or folders of them")
    t.add_argument("--open", action="store_true", help="open each finished page and show a notification")
    t.add_argument("--out", help="output folder (default: <file>.mixscribe next to the recording)")
    t.add_argument("--languages", help="languages that may be spoken, comma separated (default: any mix of hindi, telugu and english, or another language when that is what is heard)")
    t.add_argument("--terms", help="names and jargon to expect, comma separated; those that come up in every recording go into the dictionary (mixscribe words)")
    t.add_argument("--names", help='speaker names once you know them, e.g. "0=Asha,1=Me"; re-running is instant')
    t.add_argument("--english", action="store_true", help="also write a machine English translation (loads the 30B model)")
    t.add_argument("--no-speakers", action="store_true", help="skip speaker labels")
    how = t.add_mutually_exclusive_group()
    how.add_argument("--full", action="store_true", help="vote over the whole room with the 30B model as well (up to 32 GB of memory, a third of the recording's length)")
    how.add_argument("--quick", action="store_true", help="for a recording first read with --full or as one room: stop at the text of the smaller engines, "
                     "without the 30B model (Hindi and Telugu talk only; a little less exact)")
    t.set_defaults(again=False)
    w = sub.add_parser("words", help="the dictionary: names and jargon to expect in every recording")
    w.add_argument("entry", nargs="*", help='"Kubernetes", or "kuber netis = Kubernetes" when it always comes out wrong; without one, shows the dictionary')
    x = sub.add_parser("fix", help="put words of a transcript right, and remember them for later recordings")
    x.add_argument("folder", help="output folder of an earlier run")
    x.add_argument("entry", nargs="*", help='"wrong = right", or "03:12 wrong = right" for that one place')
    f = sub.add_parser("focus", help="decode one passage several more times and show where the decodes agree")
    f.add_argument("folder", help="output folder of an earlier run")
    f.add_argument("span", help="mm:ss-mm:ss")
    f.add_argument("--decodes", type=int, default=8)
    sub.add_parser("finder", help='put "Transcribe" into the right-click menu of Finder')
    sub.add_parser("selfcheck", help="run the built-in checks (no model needed)")
    argv = sys.argv[1:]
    if argv and argv[0] not in (*sub.choices, "-h", "--help"):
        argv = ["transcribe"] + argv
    args = parser.parse_args(argv)
    if args.cmd == "selfcheck":
        from .selfcheck import run
        sys.exit(run())
    if args.cmd == "finder":
        if not system.MAC:
            sys.exit("Finder is a part of macOS. Here, run: mixscribe your-recording --open")
        print(f'right-click a recording in Finder, then Quick Actions, then "{finder.NAME}" ({finder.install()})')
        return
    if args.cmd == "setup":
        sys.exit(subprocess.call([sys.executable, "-m", "mixscribe.ready", *(f"--{name}" for name in ("full", "neural") if getattr(args, name))], env={**os.environ, "HF_HUB_OFFLINE": "0"}))
    if args.cmd == "words":
        return words_of_mine(args.entry)
    if args.cmd == "fix":
        return fix(args)
    os.environ["MIXSCRIBE_PARENT"] = str(os.getpid())  # child.stop_with_parent
    system.step_back()
    try:
        if args.cmd == "transcribe":
            transcribe_all(args)
        else:
            with alone():
                focus(args)
    except Exception as error:
        if type(error).__name__ != "LocalEntryNotFoundError" and "LocalEntryNotFoundError" not in str(error):
            raise
        sys.exit("A model this needs is not on this computer yet. To fetch it, run: mixscribe setup   (with --full for --full, for talk in English alone and for other languages)")


if __name__ == "__main__":
    main()
