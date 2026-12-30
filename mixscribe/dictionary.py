"""The user's own words. FILE, one entry a line: 'Kubernetes' is a word to expect in every recording; 'kuber netis = Kubernetes'
also says how it once came out, and is put right wherever it comes out so again. Corrections for one recording lie in its own
folder (fixes.txt), there also as '03:12 cut = kite': only what was said at that moment."""
import functools
import itertools
import os
import re
import unicodedata
from pathlib import Path

from .text import norm, script_of

FILE = Path(os.environ.get("MIXSCRIBE_WORDS", Path.home() / ".config/mixscribe/names.txt"))
FIXES = "fixes.txt"
MOMENT = re.compile(r"((?:\d+:)?\d+:\d\d(?:\.\d+)?) +(?=\S)")
NEAR = 3.0  # seconds around the moment named
EVERYDAY = 3.5  # wordfreq Zipf from which a word is one that people say all the time: 'cut' 5.1, 'hello' 5.2, 'karate' 3.7, 'kuber' 1.9


def lines(file: Path) -> list[str]:
    try:
        text = file.read_text(encoding="utf-8-sig") if file.exists() else ""  # Windows' Notepad may put a mark in front
    except UnicodeDecodeError:
        raise SystemExit(f"{file} is not saved as UTF-8 text: open it in an editor and save it as UTF-8") from None
    return [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]


def parsed(line: str) -> tuple[float | None, tuple[str, ...], str]:
    """(moment, how it came out, what it should be); a plain word came out in no particular way."""
    wrong, sign, right = line.partition(" = ")
    if not sign:
        return None, (), line.strip()
    at = MOMENT.match(wrong.strip())
    moment = sum(float(part) * 60 ** n for n, part in enumerate(reversed(at[1].split(":")))) if at else None
    if at and "." not in at[1]:
        moment += 0.5  # a clock shows whole seconds, rounded down
    return moment, said(MOMENT.sub("", wrong.strip(), count=1)), right.strip()


@functools.cache
def said(text: str) -> tuple[str, ...]:
    """The words of a text as they are compared: C++ and C# are not C."""
    return tuple(word + mark for part in text.split() for word, mark in [(norm(part), "".join(c for c in part if c in "+#"))] if word for word in word.split())


def everyday(text: str) -> bool:
    """Whether people say this all the time, so that it must not be expected or replaced everywhere. In a language nobody counted (Telugu): yes."""
    from wordfreq import available_languages, zipf_frequency
    counted = available_languages()
    for word in norm(text).split():
        language = "en" if script_of(word) in ("latin", "other") else script_of(word)
        if language in counted and zipf_frequency(word, language) < EVERYDAY:
            return False
    return True


def expected(file: Path | None = None) -> list[str]:
    """The words to expect in every recording."""
    return list(dict.fromkeys(right for _, wrong, right in map(parsed, lines(file or FILE)) if right and (not wrong or not everyday(right))))


def fixes(folder: Path, file: Path | None = None) -> tuple[list[tuple], list[tuple]]:
    """What to put right in this recording: its own corrections, and those of FILE."""
    return tuple([*map(parsed, lines(source))] for source in (folder / FIXES, file or FILE))


def add(entries: list[str], file: Path) -> list[str]:
    """Writes the entries that are not in the file yet; returns those."""
    new = [entry for entry in dict.fromkeys(" ".join(entry.split()) for entry in entries) if entry and entry not in lines(file)]
    if new:
        file.parent.mkdir(parents=True, exist_ok=True)
        ended = not file.exists() or file.read_bytes()[-1:] in (b"", b"\n")
        with file.open("a", encoding="utf-8") as end:  # what stands there is never written again
            end.write("".join(["" if ended else "\n", *(f"{entry}\n" for entry in new)]))
    return new


def learned(entries: list[str]) -> list[str]:
    """What every later recording gains from corrections: the pair, or only the right word where the wrong one is a word of its own, or nothing.
    Of a correction that was corrected itself, the last word counts."""
    out, made = [], [parsed(entry) for entry in entries]
    for n, (moment, wrong, right) in enumerate(made):
        for _, before, after in made[n + 1:]:
            right = after if before == said(right) else right
        if said(right) != wrong and moment is None and not everyday(" ".join(wrong)):
            out.append(f"{' '.join(wrong)} = {right}")
        elif not everyday(right):
            out.append(right)
    return out


def fixed(words: list[dict], own: list[tuple], everywhere: list[tuple] = ()) -> list[dict]:
    """The words with every correction made; a corrected one says what it 'was'. A later correction may change what an earlier one
    wrote, never the other way round, and the recording's `own` ones win over those made `everywhere` (longest first)."""
    general = sorted(enumerate(everywhere), key=lambda entry: -len(entry[1][1]))
    special = list(enumerate(own, len(general)))
    made = set()  # a correction of one moment is made once
    for rank, (moment, wrong, right) in [*special, *general, *general, *special]:  # twice: one may find what a later one wrote
        found, i = [], 0 if wrong else len(words)  # a plain word to expect corrects nothing
        while i < len(words):
            here, j = (), i if said(words[i]["text"]) else len(words)  # a dash of its own begins nothing
            while j < len(words) and len(here) < len(wrong) and words[j].get("speaker") == words[i].get("speaker") and "sound" not in words[j]:
                here += said(words[j]["text"])
                j += 1
            if here == wrong and all(w.get("by", -1) < rank for w in words[i:j]):
                found.append((i, j))
                i = j
            else:
                i += 1
        if moment is not None:
            found = sorted((spot for spot in found if rank not in made and abs(words[spot[0]]["start"] - moment) <= NEAR), key=lambda spot: abs(words[spot[0]]["start"] - moment))[:1]
        for i, j in reversed(found):
            made.add(rank)
            words = [*words[:i], *_put(words[i:j], right, rank), *words[j:]]
    return [{k: v for k, v in w.items() if k != "by"} for w in words]


def _put(old: list[dict], right: str, rank: int) -> list[dict]:
    """`right` in the time and with the punctuation around the words it replaces."""
    marks = lambda text: "".join(itertools.takewhile(lambda c: unicodedata.category(c)[0] == "P" and c not in "+#", text))
    head = "" if marks(right) else marks(old[0]["text"])
    tail = "" if marks(right[::-1]) else marks(old[-1]["text"][::-1])[::-1]
    new, start, step = (head + right + tail).split(), old[0]["start"], (old[-1]["end"] - old[0]["start"]) / len(right.split())
    was = " ".join(w.get("was", w["text"]) for n, w in enumerate(old) if "was" not in w or not n or old[n - 1].get("was") != w["was"])
    return [{**{k: v for k, v in old[0].items() if k != "other"}, "text": text, "start": round(start + n * step, 2), "end": round(start + (n + 1) * step, 2),
             "support": min(w["support"] for w in old), "was": was, "fixed": True, "by": rank} for n, text in enumerate(new)]
