"""The transcript as one page to read and listen to: transcript.html holds the text and a small copy of the recording, so
it can be sent to a phone and opened there without anything else."""
import base64
import html
import itertools
import json
import re
import subprocess
import threading
from pathlib import Path

from . import feelings, pipeline, speakers
from .system import ffmpeg
from .text import script_of

PAGE = Path(__file__).with_name("page.html")
SPOTS = 10  # places to check that the top of the page lists: more would not be listened to
COPYING = threading.Lock()  # cli starts the copy early: whoever needs it next waits for that one
LONG_SOUND = 8.0  # a sound that goes on for this many seconds is a line of its own, not a word inside a sentence


def small_copy(wav: Path) -> bytes | None:
    """The recording as 32 kbit/s mono AAC (14 MB an hour), None when it cannot be made: the text matters more."""
    made = wav.with_name("page.m4a")
    with COPYING:
        if not made.exists():
            part = wav.with_name("page.part.m4a")
            done = subprocess.run([ffmpeg(), "-v", "error", "-y", "-i", str(wav), "-c:a", "aac", "-b:a", "32k", "-movflags", "+faststart", str(part)],
                                  capture_output=True, text=True)
            if done.returncode:
                print(f"the page has no sound: {done.stderr.strip()[-300:]}", flush=True)
                return None
            part.replace(made)
    return made.read_bytes()


def spots(words: list[dict], receipt: dict, seconds) -> list[dict]:
    """What to check by ear first: talk that has no words, stretches no two decodes agree on, then the runs of words only
    one reading has: those with a number, those with a name, the longest. At most SPOTS, in the order they are spoken."""
    found = [{"start": seconds(span.split("-")[0]), "text": f"until {span.split('-')[1]}", "why": why}
             for spans, why in ((receipt["speech_but_few_words"], "someone talks, no words written"), (receipt["not_settled"], "comes out differently every time"))
             for span in spans]
    said = [w for w in words if "sound" not in w]
    figures = {id(w) for w in pipeline.numbers(said)}
    # a capital in Latin letters away from the start of a sentence: mostly a name
    names = {id(w) for before, w in zip(said, said[1:]) if w["text"][:1].isupper() and script_of(w["text"]) == "latin" and len(w["text"]) > 2
             and not before["text"].endswith((".", "?", "!", "।"))}
    unsure = []
    for sure, run in itertools.groupby(said, key=lambda w: bool(w["support"] or "fixed" in w)):
        run = list(run)
        what = "a number" if any(id(w) in figures for w in run) else "a name?" if any(id(w) in names for w in run) else "a long run"
        if sure or (what == "a long run" and len(run) < 3):
            continue
        other = next((f"another reading has {w['other']}" for w in run if "other" in w), "only one reading has it")
        unsure.append((("a number", "a name?", "a long run").index(what), -len(run),
                       {"start": run[0]["start"], "text": " ".join(w["text"] for w in run[:8]) + (" ..." if len(run) > 8 else ""), "why": f"{what}, {other}"}))
    found += [spot for *_, spot in sorted(unsure, key=lambda u: u[:2])]
    return sorted(found[:SPOTS], key=lambda s: s["start"])


def lines(words: list[dict], names: dict[int, str], moods: list[dict]) -> list[dict]:
    """Turns, with the long sounds as notes between them. `words`: with the sounds in their places (cli.with_sounds)."""
    long = [w for w in words if "sound" in w and w.get("seconds", 0) >= LONG_SOUND]
    out = [{"start": w["start"], "note": w["text"].strip("[]")} for w in long]
    for turn in speakers.turns([w for w in words if w.get("seconds", 0) < LONG_SOUND]):
        if turn["speaker"] is None and all("sound" in w for w in turn["words"]):
            out += [{"start": w["start"], "note": w["text"].strip("[]")} for w in turn["words"]]
            continue
        out.append({"start": turn["start"], "end": turn["end"], "speaker": turn["speaker"],
                    "name": names.get(turn["speaker"], "Unknown" if turn["speaker"] is None else f"Speaker {turn['speaker']}"),
                    "mood": feelings.feeling(moods, turn["start"], turn["end"]),
                    # [text, start, 0 sure / 1 only one reading / 2 a sound, the other reading]
                    "words": [[w["text"], w["start"], 2 if "sound" in w else int(not w["support"] and "fixed" not in w), w.get("other")] for w in turn["words"]]})
    return sorted(out, key=lambda line: line["start"])


def names_in(made: Path) -> dict[int, str]:
    """The speakers' names on a page written before work/run.json kept them."""
    data = re.search(r'<script id="data" type="application/json">(.*?)</script>', made.read_text(encoding="utf-8"), re.S) if made.exists() else None
    return {t["speaker"]: t["name"] for t in json.loads(data[1])["turns"] if t.get("speaker") is not None and t["name"] != f"Speaker {t['speaker']}"} if data else {}


def render(turns: list[dict], checks: list[dict], title: str, facts: str, warnings: list[str], duration: float, wav: Path | None, draft: bool = False, folder: str = "") -> str:
    sound = small_copy(wav) if wav else None
    doc = {"title": title, "facts": facts, "warnings": warnings, "seconds": max(duration, 0.1), "draft": draft, "folder": folder, "spots": checks, "turns": turns,
           "unsure": any(w[2] == 1 for t in turns for w in t.get("words", ())),
           "audio": base64.b64encode(sound).decode() if sound else None}
    # "</script>" said in a recording must not end the page's data
    return PAGE.read_text(encoding="utf-8").replace("__TITLE__", html.escape(title)).replace("__DATA__", json.dumps(doc, ensure_ascii=False).replace("<", "\\u003c"))
