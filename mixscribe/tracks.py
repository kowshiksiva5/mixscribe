"""Every person's own track: only their talk, one stretch after the other, with their own voice (voices.split) where
another person talks too. Bodhan, trained on such tracks, reads each by itself; SraVaani reads the same clips and gives the
words their times; the transcript is then written turn by turn. On 28 tuning calls this beat the vote of all engines over
the whole room, the 30B main one included: words wrong by speaker 46.1 -> 38.7% in Telugu calls, 28.3 -> 25.2% in Hindi
ones (27 Dec 2026, docs/DETAILS.md). Loads no model."""
import collections
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio import SR, load, quiet_cuts
from .speakers import turns
from .text import collapse_loops, norm, script_runs, skeleton
from .voices import PAD as AROUND, _same

LEAST = 0.25  # seconds: a shorter stretch of talk is dropped
JOIN, PAD, GAP = 0.6, 0.2, 0.35  # seconds: a pause up to JOIN stays in, PAD more on both sides, GAP of silence between stretches
LONGEST = 29.0  # seconds in one clip: Bodhan learned on clips of up to 30
TURN = 0.5  # seconds: a longer pause ends a person's turn, and who began to talk first is written next
FADE = int(0.01 * SR)


def stretches(active: np.ndarray, stride: float, end: float) -> list[tuple[float, float]]:
    """One person's talk as (from, to), in seconds."""
    edges = np.flatnonzero(np.diff(np.r_[0, active.astype(int), 0])) * stride
    out = []
    for a, b in zip(edges[::2], edges[1::2]):
        if out and a - out[-1][1] < JOIN:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(float(max(0, a - PAD)), float(min(end, b + PAD))) for a, b in out if b - a >= LEAST]


def _alone(raw: np.ndarray, person: int, rows: list[dict], both: np.ndarray | None) -> np.ndarray:
    """The recording with this person's split voice in place of the room, wherever voices.split made one."""
    mine, end = raw.copy(), len(raw) / SR
    for row in rows:
        if row["speaker"] != person:
            continue
        a, b = row["from"], row["from"] + row["to"] - row["at"]
        lead, tail = (AROUND if a > 0 else 0), (AROUND if b < end else 0)  # what was added around the overlap
        voice = both[int((row["at"] + lead) * SR):int((row["to"] - tail) * SR)]
        at = int((a + lead) * SR)
        voice = voice[:len(mine) - at]
        if len(voice) < 2 * FADE:
            continue
        ramp = np.ones(len(voice), np.float32)
        ramp[:FADE], ramp[-FADE:] = np.linspace(0, 1, FADE), np.linspace(1, 0, FADE)
        mine[at:at + len(voice)] = mine[at:at + len(voice)] * (1 - ramp) + voice * ramp
    return mine


def cut(raw: np.ndarray, probs: np.ndarray, stride: float, rows: list[dict] = (), both: np.ndarray | None = None,
        runs: dict[int, list[tuple[float, str]]] | None = None) -> tuple[list[np.ndarray], list[dict]]:
    """Clips of one person each, and for each {'speaker', 'pieces': [(second in the clip, from, to in the recording)]}.
    `rows`, `both`: what voices.split wrote. `runs`: per person [(from second, language), ...] (languages()): then no
    clip holds two languages and each says its 'told' one."""
    clips, out = [], []
    for person in range(probs.shape[1]):
        said = (runs or {}).get(person) or [(0.0, None)]
        mine = _alone(raw, person, rows, both)
        parts, pieces, at, now = [], [], 0.0, None
        todo = []
        for a, b in stretches(probs[:, person] > 0.5, stride, len(raw) / SR):
            short = quiet_cuts(mine[int(a * SR):int(b * SR)], LONGEST, LONGEST / 2) if b - a > LONGEST else [(0, int((b - a) * SR))]
            for x, y in ((a + u / SR, a + v / SR) for u, v in short):
                edges = [x, *(t for t, _ in said[1:] if x + LEAST < t < y - LEAST), y]
                todo += zip(edges, edges[1:])
        for a, b in [*todo, (0.0, None)]:
            language = None if b is None else next((code for t, code in reversed(said) if (a + b) / 2 >= t), said[0][1])
            if parts and (b is None or at + b - a > LONGEST or language != now):
                clips.append(np.concatenate(parts))
                out.append({"speaker": person, "pieces": pieces, **({"told": now} if now else {})})
                parts, pieces, at = [], [], 0.0
            if b is None:
                break
            now = language
            if parts:
                parts.append(np.zeros(int(GAP * SR), np.float32))
                at += GAP
            parts.append(mine[int(a * SR):int(b * SR)])
            pieces.append((round(at, 3), round(a, 3), round(b, 3)))
            at += b - a
    return clips, out


def write(clips: list[np.ndarray], rows: list[dict], out: Path) -> list[dict]:
    """The clips one after the other in one file for the engines, and next to it (.json) the rows, each with where its clip
    is there ('at', 'to', seconds)."""
    ends = np.cumsum([0] + [len(clip) for clip in clips])
    rows = [{**row, "at": a / SR, "to": b / SR} for row, a, b in zip(rows, ends.tolist(), ends[1:].tolist())]
    sf.write(str(out), np.concatenate(clips) if clips else np.zeros(SR, np.float32), SR, subtype="PCM_16")
    out.with_suffix(".json").write_text(json.dumps(rows))
    return rows


def read(wav: Path) -> list[np.ndarray]:
    """The clips of write(), for the engine that reads them."""
    sound = load(wav)
    return [sound[round(row["at"] * SR):round(row["to"] * SR)] for row in json.loads(wav.with_suffix(".json").read_text())]


def placed(rows: list[dict], words: list[dict]) -> list[dict]:
    """SraVaani's words of the file of clips, at their times in the recording, each with its 'speaker'."""
    out, k = [], 0
    for w in sorted(words, key=lambda w: w["start"]):
        while k + 1 < len(rows) and w["start"] + 1e-6 >= rows[k]["to"]:
            k += 1
        row = rows[k]
        at, a, b = [p for p in row["pieces"] if p[0] <= max(0.0, w["start"] - row["at"])][-1]

        def home(t: float) -> float:  # the last word of a piece ends with it, not where the person's next talk begins
            return round(min(b, a + max(0.0, t - row["at"]) - at), 2)
        start = home(w["start"])
        out.append({"text": w["text"], "start": start, "end": max(start, home(w["end"])), "speaker": row["speaker"]})
    return sorted(out, key=lambda w: w["start"])


def languages(heard: list[dict], codes: list[str]) -> dict[int, list[tuple[float, str]]]:
    """The languages of each person, by the script SraVaani writes for them, and where they change."""
    people = collections.defaultdict(list)
    for w in heard:
        people[w["speaker"]].append(w)
    return {person: [run for run in script_runs(words) if run[1] in codes] for person, words in people.items()}


def timed(text: str, heard: list[dict], pieces: list[tuple[float, float, float]]) -> list[dict]:
    """Bodhan's words of one clip in the recording's time. A word SraVaani heard too ('support' 1) takes its time; the others
    stand between those, by length."""
    said = [word for word in re.sub(r"\.{4,}", "... ", collapse_loops(text)).split() if word.strip(".")]  # the trained reader's long dots: a hesitation
    if not said:
        return []
    ends = np.cumsum([0.0] + [b - a for _, a, b in pieces])  # the talk without the silence put between stretches

    def into(t: float) -> float:
        return next((ends[k] + min(max(0.0, t - a), b - a) for k, (_, a, b) in enumerate(pieces) if t <= b + 0.01), ends[-1])

    def back(x: float) -> float:
        k = min(max(0, int(np.searchsorted(ends, x, "right")) - 1), len(pieces) - 1)
        return pieces[k][1] + x - ends[k]

    size = np.cumsum([0.0] + [len(w) + 1 for w in said])
    both = dict(_same([skeleton(norm(w)) for w in said], [skeleton(norm(w["text"])) for w in heard]))
    known = [(0.0, 0.0)]
    for i, j in both.items():
        x = into(heard[j]["start"])
        if x >= known[-1][1] and size[i] > known[-1][0]:
            known.append((size[i], x))
    known.append((size[-1], max(ends[-1], known[-1][1])))
    at = np.interp(size, *zip(*known))
    return [{"text": w, "start": round(back(a), 2), "end": round(max(back(a), min(back(a) + b - a, back(max(a, b - 1e-6)))), 2),
             "support": int(i in both), "pass": "tracks"} for i, (w, a, b) in enumerate(zip(said, at, at[1:]))]


def woven(rows: list[dict], texts: list[str], heard: list[dict]) -> list[dict]:
    """The transcript: everybody's words, turn by turn. `heard`: placed()."""
    return whole_turns([w for row, text in zip(rows, texts) for w in row_words(row, text, heard)])


def row_words(row: dict, text: str, heard: list[dict]) -> list[dict]:
    """The words of one clip, at their times."""
    near = [w for w in heard if w["speaker"] == row["speaker"] and any(a - 0.05 <= w["start"] <= b + 0.05 for _, a, b in row["pieces"])]
    return [{**w, "speaker": row["speaker"]} for w in timed(text, near, row["pieces"])]


def settled(rows: list[dict], read: dict[int, list[dict]], near: float = 1.5) -> list[dict]:
    """The turns (speakers.turns) that will stay as they are, when only some clips are `read` ({number: row_words}): nothing of the same person
    is still unread `near` them."""
    unread = [(row["speaker"], a, b) for n, row in enumerate(rows) if n not in read for _, a, b in row["pieces"]]
    return [turn for turn in turns(whole_turns([w for n in sorted(read) for w in read[n]]))
            if not any(who == turn["speaker"] and a < turn["end"] + near and b > turn["start"] - near for who, a, b in unread)]


def whole_turns(words: list[dict]) -> list[dict]:
    """Everybody's words, turn by turn. A turn stays whole when another person says "hmm" into it, as people write such talk down."""
    whole = []
    for person in sorted({w["speaker"] for w in words}):
        for w in sorted((w for w in words if w["speaker"] == person), key=lambda w: w["start"]):
            if whole and whole[-1][-1]["speaker"] == person and w["start"] - whole[-1][-1]["end"] <= TURN:
                whole[-1].append(w)
            else:
                whole.append([w])
    return [w for turn in sorted(whole, key=lambda turn: turn[0]["start"]) for w in turn]


def blocks(words: list[dict], cuts: list[float], activity: np.ndarray, stride: float) -> list[dict]:
    """The report rows pipeline.consensus gives, for a transcript written this way: the share of a block's words both readers heard."""
    out = []
    for a, b in zip(cuts, cuts[1:]):
        here = [w["support"] for w in words if a <= w["start"] < b]
        sure = round(sum(here) / max(len(here), 1), 3)
        out.append({"start": a, "end": b, "speech": round(float(activity[int(a / stride):int(b / stride)].sum() * stride), 1), "pass": "tracks",
                    "agreement": sure, "confirmed": sure, "words": len(here), "voters": 2})
    return out
