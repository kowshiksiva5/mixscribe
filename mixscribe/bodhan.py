"""Bodhan Indic-Transcribe, two models of one design (bodhan-ai/indic-transcribe-core and -flex, Indic Open Model
License: free to run locally, credit Bodhan). Core writes Hindi, English in Indic script; Flex writes Telugu, English
in Latin letters. No word times. The network itself is in bodhan_mlx.py; it runs in a process of its own, so its memory is free again afterwards."""
import collections
import gc
import hashlib
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

from . import weights
from .audio import SR
from .child import Helper

BODHAN = "bodhan-ai/indic-transcribe-core"
BODHAN_REVISION = "e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537"  # its own Python code runs: pinned to the revision read on 20 Dec 2026
# Scripts it writes: on DiarBench tuning alone it beat mixscribe c64af0e on Hindi (strict CER -4.6, 95% interval
# -7.7 to -2.0) and matched it on Telugu (roman CER -1.3, -3.9 to +1.4) (screening log T2-10)
BODHAN_WRITES = ("te", "hi")
FLEX = "bodhan-ai/indic-transcribe-flex"
FLEX_REVISION = "ecba9bac9013c0340fe814b336897ee51ed80be9"
# Weights, tokenizer and features only: Core's pinned code runs both models. The two repositories ship the same model,
# tokenizer and feature code (compared file by file, 22 Dec 2026); this also skips Flex's second 4.9 GB copy (NeMo).
FLEX_FILES = ["*.json", "*.model", "*.safetensors"]
# Languages whose windows Flex decodes in Core's place. On DiarBench tuning Flex alone beat Core on Telugu (strict CER
# 35.96 vs 44.47, WER 50.43 vs 60.24) and lost on Hindi (42.92 vs 34.96: it loops on short answers and skips one
# speaker's turns) (screening log T2-15).
FLEX_DECODES = ("te",)
BODHAN_WINDOW = 30.0  # it trains on clips of up to 30 s; its own long-form helper cuts at pauses into <= 30 s pieces
SURE = 0.98  # Core's certainty of a language from which it overrules SraVaani; 0.95 to 0.995 gave about the same on the tuning recordings
BATCH = 8  # windows decoded side by side
REPEATS = 3  # people's own tracks: what was written so often in a row cannot come once more (bodhan_mlx.barred); 3, 4 and 6 gave 22.5, 22.5 and 22.8 % words wrong on the 14 Hindi tuning calls, no rule 25.2
OTHERS = ("as", "bn", "gu", "kn", "ml", "mr", "or", "pa", "ta")  # languages it knows for sure and that nobody here writes; from Europe it takes everything for English
GLIMPSE = 8.0  # seconds from the middle of a clip that tell its language
BEAMS, BEAM_BATCH = 5, 32  # people's own tracks: possible texts followed side by side, and clips at a time then. 5 against 1 on 14 tuning calls each, words wrong by speaker: Telugu 38.1 -> 37.4, Hindi 22.5 -> 21.8, for a third more time. 8 clips at a time against 2, same calls: 37.36 -> 37.43 and 21.82 -> 21.88; 16 at a time: 37.34 and 21.84, twice as fast as 2 (28 Dec 2026)
# Our own training on top of Bodhan (docs/DETAILS.md): te.pt for Flex's Telugu, hi.pt for Core's Hindi.
# Without the file the model reads as released. hi-spelling.pt is not a better reader: Core reads the Hindi once more with it, and only
# its spelling of English words is used (pipeline.spelled).
TUNED = Path(os.environ.get("MIXSCRIBE_TUNED", Path.home() / ".cache/mixscribe/tuned"))
TUNED_WEIGHT = 2.0  # how strongly a trained file counts when it does not say so itself: alpha 32 over rank 16, the first round


def words(wav: Path, codes: list[str], out: Path, runs: list[tuple[float, str]] = (), apart: Path | None = None) -> dict:
    """Bodhan's two readings of `wav` (transcribe), written to `out` too. `codes`: the Indic languages that may be spoken ('te', 'hi');
    `runs`: where the talk changes from one to the other, when known (audio.language_cuts); `apart`: the voices of the
    overlaps, in a file of their own (voices.split)."""
    said = Helper("bodhan", str(wav), json.dumps(codes), json.dumps(runs), str(apart or "")).answer()
    out.write_text(json.dumps(said, ensure_ascii=False))
    return said


def tracks_reader(codes: list[str], names: list[str] = ()) -> Helper:
    """A process that loads what read_tracks() needs first and waits for its file. `names`: names and jargon to expect."""
    return Helper("bodhan", "tracks", json.dumps(codes), json.dumps(names))


def tracks_read(wav: Path, reader: Helper, ended: Callable[[int, str], None]) -> dict:
    """read_tracks() over the file tracks.write made. `ended` is told the number and the text of each clip as soon as it is written."""
    return reader.tell(str(wav)).answer(lambda part: ended(*part))


def spread(text: str, a: int, b: int) -> list[dict]:
    """The words of one window (first sample, one past the last) spread evenly over it: fallback times, which retime
    replaces with times from the decodes."""
    said, span = text.split(), (b - a) / SR
    return [{"text": w, "start": round(a / SR + i * span / max(len(said), 1), 2),
             "end": round(a / SR + (i + 1) * span / max(len(said), 1), 2), "fallback_time": True} for i, w in enumerate(said)]


def load(flex: bool):
    """Core or Flex, on the GPU."""
    from .bodhan_mlx import Reader
    from .small import folder
    code = folder(BODHAN, BODHAN_REVISION, ignore_patterns=["nemo/*"])  # nemo: a second copy of the weights, 4.9 GB
    return Reader(folder(FLEX, FLEX_REVISION, allow_patterns=FLEX_FILES) if flex else code, code)


def trained_files(codes: list[str]) -> dict[str, str]:
    """Our trained files that are in place for these languages, each with the start of its SHA-256."""
    names = [f"{code}.pt" for code in codes] + (["hi-spelling.pt"] if "hi" in codes and not (TUNED / "hi.pt").exists() else [])  # a trained reader spells for itself
    return {name: hashlib.sha256((TUNED / name).read_bytes()).hexdigest()[:12] for name in names if (TUNED / name).exists()}


def tune(asr, path: Path) -> None:
    """Add trained low-rank weights ('<layer>.down' and '<layer>.up', at the file's own 'strength') to the reader's own.
    A file that is damaged, or made 'for' something else, raises before anything is changed."""
    parts = weights.read(path)
    if (made_for := parts.get("for", path.stem)) != path.stem:
        raise ValueError(f"it was made for {made_for}")
    names = [key.removesuffix(".down") for key in parts if key.endswith(".down")]
    asr.tune({name: (parts[f"{name}.down"], parts[f"{name}.up"]) for name in names}, float(parts.get("strength", TUNED_WEIGHT)))


def tuned(asr, name: str, trained: dict, failed: dict) -> bool:
    """tune() with a file of TUNED, when it is there; what goes wrong is kept in `failed`: the released model can still read."""
    if name not in trained:
        return False
    try:
        tune(asr, TUNED / name)
        return True
    except Exception as why:
        failed[name] = f"{type(why).__name__}: {why}"[:200]
        return False


def unload() -> None:
    """Hand back the memory of a model nothing refers to any more, so the next one does not load on top of it."""
    import mlx.core as mx
    gc.collect()
    mx.clear_cache()


def batches(windows: list[tuple], size: int = 0) -> list[list[tuple]]:
    """Windows (first sample, one past the last, ...) in groups of `size` (0 = BATCH), like lengths together: what a short one is
    padded with costs time and touches its last frames."""
    order = sorted(windows, key=lambda w: w[1] - w[0])
    size = size or BATCH
    return [order[i:i + size] for i in range(0, len(order), size)]


def agreed_runs(core, audio, codes: list[str], runs: list[tuple[float, str]], window: float) -> list[tuple[float, str]]:
    """`runs` after Core has listened to every stretch: where it is SURE of the other language it is right far more often
    than SraVaani, which writes hard Telugu talk as something like Marathi; where it is not, SraVaani is. Neighbours that
    now have one language are one run."""
    from .audio import language_cuts
    agreed, windows = [], language_cuts(audio, runs, window, window / 2)
    named = {w[:2]: found for group in batches(windows) for w, found in zip(group, core.heard([audio[a:b] for a, b, _ in group], codes))}
    for a, b, told in windows:
        language, certainty = named[a, b]
        language = language if certainty >= SURE or told is None else told
        if not agreed or agreed[-1][1] != language:
            agreed.append((a / SR, language))
    return agreed


def transcribe(audio, codes: list[str], runs: list[tuple[float, str]] = (), window: float = BODHAN_WINDOW, apart: list = ()) -> dict:
    """Bodhan over 16 kHz audio in windows cut at pauses, each window read by both models: 'words' by the better one for
    its language (Flex for FLEX_DECODES, Core otherwise), 'second' by the other, which votes, spells and fills holes. One language given is used as is; with several, Core names each window's
    language among them, and with `runs` (where the talk changes language) no window holds two and each word says its
    'language'. One model is on the GPU at a time. Mode 'mixed' writes numbers as digits; Flex also writes
    English in Latin letters, and its words say so ('own_latin'). `apart`: more clips, each read once, by the better model
    for its language: 'apart' has their texts. 'spelling': the Hindi windows once more, where hi-spelling.pt is there.
    'trained': our trained files in place; 'failed': those that could not be used, the released model read in their stead."""
    from .audio import language_cuts
    asr = load(False)
    runs = agreed_runs(asr, audio, codes, runs, window) if len(codes) > 1 and len(runs) > 1 else []
    windows = language_cuts(audio, runs, window, window / 2)
    open_ones = [w for w in windows if len(codes) > 1 and w[2] is None]
    guessed = {w[:2]: found[0] for group in batches(open_ones) for w, found in zip(group, asr.heard([audio[a:b] for a, b, _ in group], codes))}
    named = [(a, b, codes[0] if len(codes) == 1 else told or guessed[a, b]) for a, b, told in windows]
    clips = [(0, len(clip), n) for n, clip in enumerate(apart)]
    spoken = {n: codes[0] for *_, n in clips} if len(codes) == 1 else {
        n: found[0] for group in batches(clips) for (*_, n), found in zip(group, asr.heard([apart[n] for *_, n in group], codes))}
    said, trained, failed = {}, trained_files(codes), {}

    for flex in (False, True):
        if flex:
            asr = None
            unload()
        asr = asr or load(flex)
        for language in sorted(codes, key=lambda code: (code in FLEX_DECODES) == flex):  # the model's own language last: its training is for that one only
            if (language in FLEX_DECODES) == flex:
                tuned(asr, f"{language}.pt", trained, failed)
            for group in batches([w for w in named if w[2] == language]):
                said |= dict(zip(((flex, *w[:2]) for w in group), asr.written([audio[a:b] for a, b, _ in group], language)))
            for group in batches([c for c in clips if spoken[c[2]] == language and (language in FLEX_DECODES) == flex]):
                said |= dict(zip((n for *_, n in group), asr.written([apart[n] for *_, n in group], language)))
        hindi = [w for w in named if w[2] == "hi"]
        if not flex and hindi and tuned(asr, "hi-spelling.pt", trained, failed):  # after everything Core reads as released
            for group in batches(hindi):
                said |= dict(zip((("spelling", *w[:2]) for w in group), asr.written([audio[a:b] for a, b, _ in group], "hi")))
    asr = None
    unload()

    def reading(main: bool) -> list[dict]:
        return [{**w, **({"own_latin": True} if flex else {}), **({"language": language} if len(runs) > 1 else {})}
                for a, b, language in named for flex in ((language in FLEX_DECODES) == main,) for w in spread(said[flex, a, b], a, b)]
    spelling = [w for a, b, _ in named for w in spread(said.get(("spelling", a, b), ""), a, b)]
    return {"words": reading(True), "second": reading(False), "apart": [said[n] for *_, n in clips], "spelling": spelling, "trained": trained, "failed": failed}


def spoken_in(core, clips: list, told: list[str | None], codes: list[str]) -> tuple[list[str], str | None]:
    """The language of each clip, and the one of OTHERS that most of the talk is in, if so. A clip's language is what SraVaani heard (`told`),
    unless Core, from a look at its middle, is SURE of the other one. On 184 clips of 28 calls (29 Dec 2026) that was right in every one, as with Core on the whole clip, for a third of the time."""
    size = int(GLIMPSE * SR)
    seen = [clip[max(0, (len(clip) - size) // 2):][:size] for clip in clips]
    found = {n: core_says for group in batches([(0, len(clip), n) for n, clip in enumerate(seen)])
             for (*_, n), core_says in zip(group, core.heard([seen[n] for *_, n in group], [*codes, *OTHERS]))}
    usual = next((code for code, _ in collections.Counter(filter(None, told)).most_common(1)), None)  # where SraVaani heard nothing it can write
    spoken, talk = [], collections.Counter()
    for n, clip in enumerate(clips):
        language, certainty = found[n]
        talk[language if certainty >= SURE else None] += len(clip)
        written = language if language in codes else None
        spoken.append(written if written and certainty >= SURE else told[n] or usual or written or core.heard([seen[n]], codes)[0][0])
    top = max(talk, key=talk.get, default=None)
    return spoken, top if top in OTHERS and 2 * talk[top] > talk.total() else None


def read_tracks(asked, codes: list[str], names: list[str] = (), ended: Callable[[int, str], None] | None = None) -> dict:
    """People's own tracks (tracks.cut), each clip read once by the trained reader of its language: 'texts', 'languages'.
    `asked` gives the clips, and the language SraVaani heard in each, once the first model is there; `ended` is told each clip's text at once."""
    asr = load(codes[0] in FLEX_DECODES if len(codes) == 1 else False)
    clips, told = asked()
    spoken, other = ([codes[0]] * len(clips), None) if len(codes) == 1 else spoken_in(asr, clips, told, codes)
    said, trained, failed = {}, trained_files(codes), {}
    for flex in (False, True):
        mine = [(0, len(clip), n) for n, clip in enumerate(clips) if (spoken[n] in FLEX_DECODES) == flex]
        if not mine:
            continue
        if flex and len(codes) > 1:
            asr = None
            unload()
            asr = load(True)
        for language in sorted({spoken[n] for *_, n in mine}):
            tuned(asr, "hi-spelling.pt" if language == "hi" else f"{language}.pt", trained, failed)
            for group in batches([w for w in mine if spoken[w[2]] == language], BEAM_BATCH):
                numbers = [n for *_, n in group]
                told_of = ended and (lambda clip, text, numbers=numbers: ended(numbers[clip], text))
                said |= dict(zip(numbers, asr.written([clips[n] for n in numbers], language, REPEATS, BEAMS, asr.names(names), told_of)))
    return {"texts": [said[n] for n in range(len(clips))], "languages": spoken, "other": other, "trained": trained, "failed": failed}


if __name__ == "__main__":  # python -m mixscribe.bodhan <wav> <["te", "hi"]> <[[second, language], ...]> <voices.wav or "">
    from .audio import decode
    from .child import order, stop_with_parent
    stop_with_parent()
    if sys.argv[1] == "tracks":  # python -m mixscribe.bodhan tracks <codes> <["name", ...]>, then its order: tracks.wav
        from . import tracks

        def asked():
            wav = Path(order())
            return tracks.read(wav), [row.get("told") for row in json.loads(wav.with_suffix(".json").read_text())]
        print(json.dumps(read_tracks(asked, json.loads(sys.argv[2]), json.loads(sys.argv[3]), lambda clip, text: print(json.dumps([clip, text]), flush=True)), ensure_ascii=False))
        sys.exit()
    voices = []
    if sys.argv[4]:
        both = decode(Path(sys.argv[4]))
        voices = [both[int(row["at"] * SR):int(row["to"] * SR)] for row in json.loads(Path(sys.argv[4]).with_suffix(".json").read_text())]
    print(json.dumps(transcribe(decode(Path(sys.argv[1])), json.loads(sys.argv[2]), json.loads(sys.argv[3]), apart=voices), ensure_ascii=False))
