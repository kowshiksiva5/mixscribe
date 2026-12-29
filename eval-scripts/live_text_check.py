"""live_text_check.py <finished run folder> [clips]: Bodhan reads the tracks of an earlier run once more; its texts are held against the ones kept there.
Says how long it took and how much memory it held. [clips]: only so many, spread over the recording (0 = all)."""
import json, os, resource, sys, time
from pathlib import Path
os.environ["HF_HUB_OFFLINE"] = "1"; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mlx.core as mx, numpy as np
from rapidfuzz.distance import Levenshtein
from mixscribe import audio, bodhan, text, tracks

work, most = Path(sys.argv[1]) / "work", int(sys.argv[2]) if len(sys.argv) > 2 else 0
was, raw = json.loads((work / "tracks_bodhan.json").read_text()), audio.load(work / "raw.wav")
both = audio.load(work / "voices.wav") if (work / "voices.wav").exists() else None
apart = json.loads((work / "voices.json").read_text()) if both is not None else []
diar = np.load(work / "speakers.npz"); heard = json.loads((work / "tracks_sravaani.json").read_text()); codes = ["hi", "te"]
clips, rows = tracks.cut(raw, diar["probs"], float(diar["stride"]), apart, both, tracks.languages(heard, codes))
assert [[list(p) for p in r["pieces"]] for r in rows] == [[list(p) for p in r["pieces"]] for r in was["rows"]], "the tracks are not cut as they were then"
picked = range(len(clips)) if not most or most >= len(clips) else sorted({round(x) for x in np.linspace(0, len(clips) - 1, most)})
start = time.time(); now = bodhan.read_tracks(lambda: ([clips[n] for n in picked], [rows[n].get("told") for n in picked]), codes); took = time.time() - start
wrong = words = same = 0
for n, new in zip(picked, now["texts"]):
    a, b = text.norm(was["texts"][n]).split(), text.norm(new).split(); off = Levenshtein.distance(a, b)
    words += len(a); wrong += off; same += was["texts"][n] == new
    if off: print(f"clip {n}, {len(clips[n]) / audio.SR:.0f} s, {off} of {len(a)} words differ\n  then: {was['texts'][n][:300]}\n  now:  {new[:300]}")
said = sum(len(clips[n]) for n in picked) / audio.SR
print(f"{same} of {len(picked)} texts the same to the letter; {wrong} of {words} words differ ({wrong / max(words, 1):.1%}); {said:.0f} s of talk in {took:.1f} s; "
      f"GPU memory at most {mx.get_peak_memory() / 1e9:.1f} GB, process {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.1f} GB; languages {'the same' if now['languages'] == [was['languages'][n] for n in picked] else 'DIFFERENT'}; failed: {now['failed']}")
