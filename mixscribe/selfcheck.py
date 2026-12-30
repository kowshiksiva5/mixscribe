"""Checks that need no model or recording: `mixscribe selfcheck`. Fails loudly if the text, audio or consensus logic breaks."""
import argparse
import contextlib
import io
import json
import os
import plistlib
import signal
import subprocess
import sys
import tempfile
import time
from hashlib import sha256
from pathlib import Path
from unittest import mock

import mlx.core as mx
import numpy as np

from . import audio, bodhan, bodhan_mlx, child, cli, denoise, dictionary, feelings, finder, neural, page, pipeline, small, sounds, speakers, system, tracks, voices
from .cli import (USUAL, claim, fitting, focus_plans, marked, other_readings, recognised, render_markdown, render_srt, sample_windows, seconds,
                  talk_windows, unexpected, with_sounds)
from .engines import looping_tail, prompt_for, reread_tail
from .text import collapse_loops, english_for, loop_share, norm, script_of, romanise, script_runs, skeleton


def run() -> int:
    # Indic vowel signs survive normalisation (the classic \w bug drops them and inflates scores).
    assert norm("मीटिंग, में!") == "मीटिंग में" and norm("జీతం.") == "జీతం"
    # One key for a word whatever script it was written in.
    assert skeleton("meeting") == skeleton("मीटिंग") == skeleton("మీటింగ్") == "mtng"
    assert skeleton("company") == skeleton("कंपनी") == skeleton("కంపెనీ")
    assert script_of("बात") == "hi" and script_of("జీతం") == "te" and script_of("salary") == "latin"
    assert [skeleton(w) for w in "मीटिंग में salary की बात हुई".split()] == [skeleton(w) for w in "meeting में सैलरी की baat hui".split()]
    # Figures keep every digit: 10 is not 100, 1.5 is not 15; a thousands comma changes nothing.
    assert len({skeleton(n) for n in ("10", "100", "1000", "1.5", "15", "11", "1")}) == 7 and skeleton("1,000") == skeleton("1000")
    assert skeleton("coffee") == skeleton("cofee")  # doubled letters still fold
    # an untimed engine writes English in Indic script: Latin spelling comes from a decode only for English words
    assert english_for("first", "फर्स्ट") and english_for("school", "స్కూల్") and not english_for("mere", "मेरे")
    assert not english_for("hain", "हैं") and not english_for("andi", "అండి") and not english_for("anna", "అన్న")
    # Loops are seen and collapsed; normal speech is not flagged.
    assert loop_share("we were doing " * 50) > 0.9 and loop_share("so the plan is to talk to him next week about it") == 0
    assert len(collapse_loops("we were doing, " * 40)) < 40
    assert looping_tail(list(range(50)) + [7, 8, 9] * 12) == 33 and looping_tail(list(range(50)) + [7, 7, 7, 7]) == 0
    # A long passage written out a second time is cut back to the end of its first copy; ordinary text is left alone.
    passage = list(range(1000, 1170))
    assert reread_tail(list(range(60)) + passage + passage[:40]) == 40 and reread_tail(list(range(60)) + passage) == 0

    # Windows tile the recording exactly.
    for duration in (50.0, 200.0, 1919.1, 7570.0):
        windows = pipeline.plan_windows(duration)
        assert windows[0][0] == 0.0 and windows[-1][1] == duration
        assert all(a[1] == b[0] for a, b in zip(windows, windows[1:]))
        assert all(b - a <= pipeline.WINDOW * 4 / 3 + 1 for a, b in windows)

    # A pass is a chain: a window that fails with its lead-in is retried plain, an early stop or a loop resumes from the
    # last word, and a stretch nothing decodes is left out of the spans instead of being counted as silence.
    class Scripted:
        """Speaks two words a second, each named after its time; misbehaves where the script says so."""
        def __init__(self, script):
            self.script, self.calls = script, []

        def transcribe(self, clip, prompt, offset=0.0, lead_text="", lead_seconds=0.0):
            start, end = offset + lead_seconds, offset + len(clip) / pipeline.SR
            how = self.script.get((round(start), bool(lead_text)), "ok")
            self.calls.append((round(start), bool(lead_text), how))
            stop = {"ok": end, "early": start + 60, "loop": start + 40, "gist": start + 3}[how]
            times = np.arange(offset, stop - 0.01, 0.5)
            return {"text": "", "stopped": "loop" if how == "loop" else "end",
                    "words": [{"text": f"w{int(t * 2)}", "start": float(t), "end": float(t) + 0.4} for t in times]}
    sound = np.zeros(int(400 * pipeline.SR), dtype=np.float32)
    for script, spans in (({}, [[0.0, 180.0], [180.0, 400.0]]),
                          ({(180, True): "gist"}, [[0.0, 180.0], [180.0, 400.0]]),
                          ({(0, False): "early", (240, True): "loop"}, None),
                          ({(180, True): "gist", (180, False): "gist"}, [[0.0, 180.0], [240.0, 400.0]])):
        engine = Scripted(script)
        got = pipeline.run_pass(engine, sound, "", 180.0, None, 0.01, log=lambda *_: None)
        names = [w["text"] for w in got["words"]]
        assert len(names) == len(set(names)) and names == sorted(names, key=lambda n: int(n[1:])), "a chained pass repeats or reorders words"
        covered = sum(b - a for a, b in got["spans"])
        assert abs(len(names) - 2 * covered) <= 2 * len(got["spans"]), (script, len(names), got["spans"])
        if spans:
            assert got["spans"] == spans, (script, got["spans"])
        else:
            assert got["spans"][0] == [0.0, 59.9] and got["spans"][-1][1] == 400.0 and covered > 399, got["spans"]
    assert (180, False, "gist") in engine.calls
    # A window with nothing before it gets a primer from another part of the recording, never one cut from itself.
    spoken = [{"text": "बात" if i % 2 else "meeting", "start": i * 0.5, "end": i * 0.5 + 0.4} for i in range(800)]
    found = pipeline.primers(spoken, 400.0, native=True)
    assert len(found) == 3 and found[0]["end"] < 100 < found[1]["start"] < 300 < found[2]["start"], found
    assert not pipeline.primers([w for w in spoken if w["text"] == "meeting"], 400.0, native=True)  # no Indic script: not a primer here
    engine = Scripted({(0, False): "gist"})
    got = pipeline.run_pass(engine, sound, "", 180.0, None, 0.01, primers=found, log=lambda *_: None)
    assert got["spans"][0][0] == 0.0 and engine.calls[0][:2] == (0, True) and len(sound) / pipeline.SR - got["spans"][-1][1] < 1
    # A decode that reads its primer out again is thrown away, and the window is decoded another way.
    class Reciting(Scripted):
        def transcribe(self, clip, prompt, offset=0.0, lead_text="", lead_seconds=0.0):
            got = super().transcribe(clip, prompt, offset, lead_text, lead_seconds)
            if lead_text.startswith("primer"):
                got["words"] = [{**w, "text": f"primer{i % 50}"} for i, w in enumerate(got["words"])]
            return got
    engine = Reciting({})
    primer = {"start": 350.0, "end": 375.0, "text": " ".join(f"primer{i}" for i in range(50))}
    got = pipeline.run_pass(engine, sound, "", 180.0, None, 0.01, primers=[primer], primer_first=True, log=lambda *_: None)
    assert engine.calls[:2] == [(0, True, "ok"), (0, False, "ok")] and not any("primer" in w["text"] for w in got["words"])
    # One stretch decoded again: it starts from the given lead-in, and only its own words and span come back.
    engine = Scripted({})
    lead = [{"text": f"w{int(t * 2)}", "start": float(t), "end": float(t) + 0.4} for t in np.arange(180.0, 200.0, 0.5)]
    got = pipeline.run_pass(engine, sound, "", 180.0, None, 0.01, start=200.0, end=300.0, lead=lead, log=lambda *_: None)
    assert got["spans"] == [[200.0, 300.0]] and engine.calls[0][:2] == (200, True)
    assert 200.0 <= got["words"][0]["start"] < 201.0 and 299.0 <= got["words"][-1]["start"] < 300.0
    assert pipeline.crammed([{"start": 10.0 + i * 0.1} for i in range(90)]) and not pipeline.crammed([{"start": i * 0.3} for i in range(90)])

    # Decodes that agree on the words but not on where they sit are moved onto one timeline before they are compared.
    said = [a + b + c for a in "bdfgk" for b in "lmnrt" for c in "sjvd"]
    def placed(shift_from=None, shift=0.0):
        return {"words": [{"text": w, "start": i * 0.3 + (shift if shift_from is not None and i >= shift_from else 0.0),
                           "end": i * 0.3 + 0.2 + (shift if shift_from is not None and i >= shift_from else 0.0)} for i, w in enumerate(said)],
                "spans": [[0.0, 80.0]]}
    moved = pipeline.retime({"a": placed(), "b": placed(40, 40.0), "c": placed()})
    assert max(abs(x["start"] - y["start"]) for x, y in zip(moved["a"]["words"], moved["b"]["words"])) < 0.5
    assert max(abs(x["start"] - i * 0.3) for i, x in enumerate(moved["a"]["words"])) < 0.5  # the two that agreed stay put
    both = pipeline.retime({"a": placed(), "b": placed(40, 40.0)})
    assert max(abs(x["start"] - y["start"]) for x, y in zip(both["a"]["words"], both["b"]["words"])) < 0.5
    # One wrong pairing is dropped; it must not pile the words after it onto a single instant.
    assert pipeline._rising([1.0, 2.0, 9.0, 3.0, 4.0, 4.0, 5.0]) == [0, 1, 3, 4, 5, 6]
    # an untimed engine (Bodhan) takes its times from the decodes and never gives them; its Indic-script English
    # gets the decode's Latin spelling, its Hindi stays Hindi
    timed_words = [{"text": t, "start": i * 0.4, "end": i * 0.4 + 0.3} for i, t in enumerate("यह trailer बहुत अच्छा hain dekho".split())]
    bodhan_words = [{"text": t, "start": 20.0 + i, "end": 20.5 + i} for i, t in enumerate("यह ट्रेलर बहुत अच्छा हैं देखो".split())]
    lined_up = pipeline.retime({"a": {"words": timed_words, "spans": [[0, 30]]}, "b": {"words": bodhan_words, "spans": [[0, 30]], "witness": True, "untimed": True, "writes": ("te", "hi")}})
    assert [w["start"] for w in lined_up["a"]["words"]] == [w["start"] for w in timed_words] and abs(lined_up["b"]["words"][3]["start"] - 1.2) < 0.01
    # Two decodes stamp a sentence 10 s late in Latin letters, which the timed second engine, right, does not line up
    # with. The untimed engine lines up with all three and must be placed by the second engine, not by the two.
    sentence, in_latin = "मैं कल सुबह दिल्ली जाकर उससे मिलूंगा".split(), "main kal subah dilli jakar usse milunga".split()
    ten_late = [{"text": t, "start": 20.0 + i, "end": 20.5 + i} for i, t in enumerate(in_latin)]
    on_time = [{"text": t, "start": 10.0 + i, "end": 10.5 + i} for i, t in enumerate(sentence)]
    with mock.patch.object(pipeline, "align", lambda a, b, x, y: [] if {round(x[0]), round(y[0])} == {10, 20} else [(i, i) for i in range(len(a))]):
        placed_last = pipeline.retime({"a": {"words": ten_late}, "b": {"words": ten_late}, "w": {"words": on_time, "witness": True},
                                "u": {"words": [{**w, "start": 0.1 * i, "end": 0.1 * i + 0.1} for i, w in enumerate(on_time)], "witness": True, "untimed": True}})
    assert [w["start"] for w in placed_last["u"]["words"]] == [w["start"] for w in on_time], placed_last["u"]["words"]
    # The main engine is late all along and shares only three words with the second engine, which the untimed one knows
    # well: the second engine's clock holds, though so few shared words are not enough by themselves.
    main = [{"text": f"filler{chr(97 + i)}", "start": 30.0 + i, "end": 30.5 + i} for i in range(20)] + [{**w, "start": w["start"] + 10, "end": w["end"] + 10} for w in on_time[2:5]]
    main.sort(key=lambda w: w["start"])
    few = {"a": {"words": main}, "b": {"words": main}, "w": {"words": on_time, "witness": True}}
    known = pipeline.retime({**few, "u": {"words": [{**w, "start": 0.1 * i, "end": 0.1 * i + 0.1} for i, w in enumerate(on_time)], "witness": True, "untimed": True}})
    assert [w["start"] for w in known["u"]["words"]] == [w["start"] for w in on_time] and pipeline.retime(few)["w"]["words"][3]["start"] == 23.0
    # The second engine hears the start and the end of a talk; the nine words between are lined up only with a decode
    # that stamps them 40 s late. They stay between the two ends and do not push the end away.
    talk = [{"text": a + "a" + b + "a", "start": 10.0 + i, "end": 10.5 + i} for i, (a, b) in enumerate((a, b) for a in "bdgk" for b in "lmnrs")][:17]
    late = [{**w, "start": w["start"] + 40, "end": w["end"] + 40} for w in talk[5:14]]
    near = pipeline.retime({"a": {"words": late}, "w": {"words": talk[:5] + talk[14:], "witness": True},
                            "u": {"words": [{**w, "start": 0.1 * i, "end": 0.1 * i + 0.1} for i, w in enumerate(talk)], "witness": True, "untimed": True}})
    assert max(abs(w["start"] - right["start"]) for w, right in zip(near["u"]["words"], talk)) < 0.5, near["u"]["words"]
    assert [w["text"] for w in pipeline.latin_english(lined_up)["b"]["words"]] == "यह trailer बहुत अच्छा हैं देखो".split()
    # any other reading spells, and Bodhan's second reading is never respelled itself
    spelled = pipeline.latin_english({"s": {**lined_up["a"], "witness": True}, "b": lined_up["b"], "b2": {**lined_up["b"], "writes": (), "second": True}})
    assert "trailer" in [w["text"] for w in spelled["b"]["words"]] and "trailer" not in [w["text"] for w in spelled["b2"]["words"]]
    # a model that writes English in Latin letters itself (Bodhan Flex marks its words) is not respelled from a decode
    lined_up["b"]["words"] = [{**w, "own_latin": True} for w in lined_up["b"]["words"]]
    assert [w["text"] for w in pipeline.latin_english(lined_up)["b"]["words"]] == [w["text"] for w in bodhan_words]
    hindi, telugu_letters = [{"text": t} for t in "यह बहुत अच्छा है".split()], [{"text": t} for t in "యహ బహుత్ అచ్ఛా హై".split()]
    assert pipeline._same_script(hindi, [hindi]) and not pipeline._same_script(telugu_letters, [hindi, hindi])
    assert not pipeline._same_script(hindi, [hindi, telugu_letters])  # the others hear two Indic languages there
    # English gets its own letters from the spelling reading; 'या' and a word it writes in Hindi elsewhere stay, and so does a word it heard otherwise
    row = lambda said: [{"text": t, "start": float(i), "end": i + 0.5} for i, t in enumerate(said.split())]
    ours, theirs = row("दैट इज या बहुत मोबाइल है बस से टू ऑफिस में कल बस"), row("that is yeah बहुत mobile है बस से to building में कल bus")
    assert " ".join(w["text"] for w in pipeline.spelled(ours, theirs)) == "that is या बहुत mobile है बस से to ऑफिस में कल बस"
    assert pipeline.spelled(ours, []) == ours and pipeline.spelled([], theirs) == []
    doubted = [{**w, "support": 0, "other": other} for w, other in zip(row("मोबाइल मोबाइल"), ("mobile", "मोबाइलें"))]
    assert pipeline.spelled(doubted, row("mobile mobile")) == [{"text": "mobile", "was": "मोबाइल", "start": 0.0, "end": 0.5, "support": 0},
                                                               {"text": "mobile", "was": "मोबाइल", "start": 1.0, "end": 1.5, "support": 0, "other": "मोबाइलें"}]
    # our trained files: only those for the languages asked, and a trained Hindi reader spells for itself
    with tempfile.TemporaryDirectory() as folder, mock.patch.object(bodhan, "TUNED", Path(folder)):
        assert bodhan.trained_files(["hi", "te"]) == {}
        for name in ("te.pt", "hi-spelling.pt"):
            (Path(folder) / name).write_bytes(name.encode())
        assert list(bodhan.trained_files(["hi", "te"])) == ["te.pt", "hi-spelling.pt"] and list(bodhan.trained_files(["te"])) == ["te.pt"]
        (Path(folder) / "hi.pt").write_bytes(b"")
        assert list(bodhan.trained_files(["hi"])) == ["hi.pt"]
    looped = [{"text": t} for t in "यह बहुत अच्छा है".split() + ["कर्मचारी"] * 69]
    talk = [{"text": f"word{chr(97 + i % 26)}{chr(97 + i // 26)}"} for i in range(60)]
    assert pipeline._loops(looped) and not pipeline._loops(talk + [{"text": "bye"}] * 7)  # a few real repeats are talk
    # a child engine ends once the run that started it is gone
    waits = "import sys, time; sys.path.insert(0, sys.argv[1]); from mixscribe.child import stop_with_parent; stop_with_parent(0.1); print('up', flush=True); time.sleep(30)"
    starts = (f"import os, subprocess, sys; print(subprocess.Popen([sys.executable, '-c', {waits!r}, sys.argv[1]], "
              "env={**os.environ, 'MIXSCRIBE_PARENT': str(os.getpid())}).pid, flush=True); import time; time.sleep(30)")
    parent = subprocess.Popen([sys.executable, "-c", starts, str(Path(__file__).resolve().parent.parent)], stdout=subprocess.PIPE, text=True)
    orphan = int(parent.stdout.readline())
    assert parent.stdout.readline().strip() == "up"  # the child writes to the same pipe once it watches
    parent.kill()
    parent.wait()
    for _ in range(50):
        if str(orphan) not in subprocess.run(["tasklist", "/fi", f"pid eq {orphan}"] if system.WINDOWS else ["ps", "-p", str(orphan)], capture_output=True, text=True).stdout:
            break
        time.sleep(0.1)
    else:
        os.kill(orphan, signal.SIGTERM)
        raise AssertionError("a child engine outlived its run")
    stray = placed()
    stray["words"][50]["start"] += 20.0
    spread = np.diff([w["start"] for w in pipeline.retime({"a": placed(), "b": stray, "c": placed()})["a"]["words"]])
    assert spread.min() > 0.1, spread.min()
    assert pipeline.align(["x", "y"], ["x", "y", "x", "y"], [10.0, 11.0], [10.0, 11.0, 100.0, 101.0]) == [(0, 0), (1, 1)]
    # The second engine is the clock: two decodes of the main engine that are both 6 s late end up on its times.
    behind = {"a": placed(0, 6.0), "b": placed(0, 6.0), "w": {**placed(), "witness": True}}
    on_clock = pipeline.retime(behind)
    assert max(abs(x["start"] - i * 0.3) for name in "abw" for i, x in enumerate(on_clock[name]["words"])) < 0.5
    assert behind["a"]["words"][0]["start"] == 6.0  # the input keeps its own times
    # A second engine that shares little with the decodes (the wrong language for the recording) is not the clock.
    stranger = {"words": [{"text": said[i] if i < 6 else f"zz{i}q", "start": i * 0.3, "end": i * 0.3 + 0.2} for i in range(100)],
                "spans": [[0.0, 80.0]], "witness": True}
    off_clock = pipeline.retime({"a": placed(0, 6.0), "b": placed(0, 6.0), "w": stranger})
    assert abs(off_clock["a"]["words"][50]["start"] - (50 * 0.3 + 6.0)) < 0.5
    assert pipeline.align(["x", "y"], ["x", "y"], [0.0, 1.0], [500.0, 501.0]) == []  # too far apart to be the same words
    # Long lists are lined up in chunks: a word of the other list is never paired twice across a chunk edge.
    pairs = pipeline.align(["x"] * 6, ["x"] * 3, [0.0] * 6, [0.0] * 3, chunk=2)
    assert len(pairs) == 3 and len({j for _, j in pairs}) == 3, pairs
    # Inside a block a word confirms the same word only when it is near in time, and a one-letter key (है, का, the, to
    # all shrink to one letter) only next to another confirmed word.
    assert pipeline._partners(["bnk", "mny"], ["bnk", "mny"], [1.0, 2.0], [20.0, 21.0]) == [-1, -1]
    assert pipeline._partners(["h", "bnk", "k"], ["k", "xyz", "h", "bnk"], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0]) == [2, 3, -1]
    # The same audio decoded the same way is one voter; a decode that differs anywhere in its own stretch is another.
    once = {"words": [{"text": "a", "start": 1.0}, {"text": "b", "start": 2.0}], "spans": [[0.0, 10.0]]}
    longer = {"words": once["words"] + [{"text": "c", "start": 12.0}], "spans": [[0.0, 20.0]]}
    assert pipeline.repeats(once, longer) and not pipeline.repeats(longer, once)

    # Consensus keeps what two passes agree on and drops a one-off hallucination.
    def timed(text, t0=0.0):
        return [{"text": w, "start": t0 + i * 0.5, "end": t0 + i * 0.5 + 0.4} for i, w in enumerate(text.split())]
    def voter(text, spans=((0.0, 30.0),)):
        return {"words": timed(text), "spans": [list(s) for s in spans]}
    passes = {"a": voter("उन्होंने कहा retention bonus छह महीने बाद देंगे"),
              "b": voter("unhone kaha retention bonus chhah mahine baad denge"),
              "c": voter("the network learns to map images to the caption space and so on")}
    words, rows = pipeline.consensus(passes, [0.0, 30.0])
    assert rows[0]["pass"] in ("a", "b") and all(w["support"] >= 1 for w in words), rows
    # SraVaani's windows end at a pause: noise with a 0.3 s silence at 12.5 s is cut there, and no window runs past 15 s.
    # what computes on a processor outside macOS gives what MLX gives
    import mlx.core as mx

    from . import processor
    rng = np.random.default_rng(3)
    q, k, v, x = (mx.array(rng.normal(scale=3, size=(2, 4, n, 8)).astype(np.float32)) for n in (5, 7, 7, 600))
    for mask in (None, "causal", mx.array(rng.random((2, 1, 5, 7)) < 0.7), mx.array(rng.normal(size=(5, 7)).astype(np.float32))):
        assert abs(processor.attention(q, k, v, scale=0.3, mask=mask) - processor.WAS["attention"](q, k, v, scale=0.3, mask=mask)).max() < 1e-4
    assert all(abs(getattr(processor, name)(x, **more) - processor.WAS[name](x, **more)).max() < 1e-5 for name, more in (("softmax", {"axis": -1}), ("sigmoid", {}), ("erf", {})))

    from .audio import SR, language_cuts, quiet_cuts
    noise = np.random.default_rng(0).normal(0, 0.1, 40 * SR).astype(np.float32)
    noise[int(12.5 * SR):int(12.8 * SR)] = 0
    cuts = quiet_cuts(noise, 15, 7.5)
    assert [(a, b) for a, b, _ in language_cuts(noise, [], 15, 7.5)] == cuts == [(a, b) for a, b, _ in language_cuts(noise, [(0.0, "te")], 15, 7.5)]
    assert abs(cuts[0][1] / SR - 12.65) < 0.2 and all(b - a <= 15 * SR for a, b in cuts) and cuts[-1][1] == len(noise), cuts
    # Bodhan's windows never hold two languages: a change heard at 12.4 s is cut in the silence near it, one under a second after
    # another joins the next run, and no sound is left out.
    by_language = language_cuts(noise, [(0.0, "te"), (12.4, "hi"), (25.0, "te"), (25.7, "hi")], 30, 15)
    assert [w[2] for w in by_language] == ["te", "hi", "hi"] and abs(by_language[0][1] / SR - 12.65) < 0.2, by_language
    assert [b for _, b, _ in by_language] == [*(a for a, _, _ in by_language[1:]), len(noise)] and by_language[0][0] == 0, by_language
    assert len({w[2] for w in language_cuts(noise, [(0.0, "te"), (39.6, "hi")], 30, 15)}) == 1  # no window for the last blink of a file
    # The vote gets a border at every change; one by the clock close to it goes, and so does a change that leaves a sliver.
    spoken = [{"text": "x", "start": t, "end": t + 1.0, "language": code} for t, code in ((32, "te"), (33, "hi"), (44, "hi"), (45, "te"), (47, "hi"), (87, "hi"), (88, "te"))]
    assert pipeline.switch_borders([0.0, 30.0, 60.0, 90.0], spoken) == [0.0, 33.0, 45.0, 60.0, 90.0], pipeline.switch_borders([0.0, 30.0, 60.0, 90.0], spoken)
    # Who names the language of a stretch: Core where it is SURE, else SraVaani; stretches that then agree are one again.
    said = [("te", 1.0), ("te", 0.9), ("hi", 0.7), ("te", 0.99)]  # sure of Telugu up to 13 s, unsure after
    at = lambda clip: round((clip.ctypes.data - noise.ctypes.data) / noise.itemsize / SR / 10)
    core = mock.Mock(heard=lambda clips, codes: [said[at(clip)] for clip in clips])
    agreed = bodhan.agreed_runs(core, noise, ["hi", "te"], [(0.0, "hi"), (10.0, "hi"), (20.0, "te"), (30.0, "hi")], 30)
    assert [code for _, code in agreed] == ["te", "hi", "te"] and all(abs(at - t) < 0.7 for (at, _), t in zip(agreed, (0, 10, 20))), agreed
    assert pipeline.switch_borders([0.0, 30.0, 60.0], [{k: w[k] for k in ("text", "start", "end")} for w in spoken]) == [0.0, 30.0, 60.0]
    # One script, different spelling, is a dispute, not a confirmation: two decodes say CEO, one says CIO.
    for right, wrong in (("CEO", "CIO"), ("కలం", "కాలం")):
        said = f"the new {right} joined the team on monday morning"
        words, rows = pipeline.consensus({"a": voter(said.replace(right, wrong)), "b": voter(said), "c": voter(said)}, [0.0, 30.0])
        assert right in [w["text"] for w in words] and wrong not in [w["text"] for w in words], (right, [w["text"] for w in words])
        words, rows = pipeline.consensus({"a": voter(said.replace(right, wrong)), "b": voter(said)}, [0.0, 30.0])
        assert rows[0]["confirmed"] < 1.0, rows  # two decodes that differ on one word: that word is not confirmed
    assert pipeline.Mark("मीटिंग") == pipeline.Mark("meeting") and pipeline.Mark("CEO") != pipeline.Mark("CIO")
    assert pipeline.Mark("pradhamikanga") == pipeline.Mark("pradamikanga") and pipeline.Mark("kaalam") == pipeline.Mark("kalam")
    # An engine flagged to write Telugu writes the block where it hears Telugu, though two Latin decodes agree with each
    # other; in a Hindi block it only votes.
    telugu = {**voter("ఈ రోజు meeting లో మనం budget గురించి మాట్లాడాలి"), "witness": True, "writes": {"te"}}
    latin = "ee roju meeting lo manam budget gurinchi matladali"
    words, rows = pipeline.consensus({"a": voter(latin), "b": voter(latin), "s": telugu}, [0.0, 30.0])
    assert rows[0]["pass"] == "s" and words[0]["text"] == "ఈ", (rows, [w["text"] for w in words])
    assert not pipeline.unsettled([{**rows[0], "speech": 20}]), "a routed block needs no more decodes"
    hindi = {**voter("आज की meeting में हम budget पर बात करेंगे"), "witness": True, "writes": {"te"}}
    words, rows = pipeline.consensus({"a": voter("aaj ki meeting mein hum budget par baat karenge"), "b": voter("aaj ki meeting mein hum budget par baat karenge"), "s": hindi}, [0.0, 30.0])
    assert rows[0]["pass"] in ("a", "b"), rows
    # Where the untimed writer (Bodhan) is routed it writes alone: the timed writer, though more decodes agree with it,
    # votes. Where the timed writer heard the script change inside the block, it stays in and the agreement decides.
    untimed = {**voter("ఈ రోజు meeting లో వాళ్ళు budget కోసం మాట్లాడాలి"), "witness": True, "writes": {"te"}}
    words, rows = pipeline.consensus({"a": voter(latin), "b": voter(latin), "s": telugu, "u": untimed}, [0.0, 30.0])
    assert rows[0]["pass"] == "s", rows  # as one more timed writer it loses the block on agreement
    words, rows = pipeline.consensus({"a": voter(latin), "b": voter(latin), "s": telugu, "u": {**untimed, "untimed": True}}, [0.0, 30.0])
    assert rows[0]["pass"] == "u", rows
    more = " ఇంకా చాలా పని ఉంది మనకు అందరూ రేపు ఉదయం తొందరగా రావాలి అని చెప్పారు"
    switch = {**voter("ఈ రోజు meeting లో మనం budget గురించి మాట్లాడాలి" + more + " आज की meeting में हम"), "witness": True, "writes": {"te"}}
    one_script = {**voter("ఈ రోజు meeting లో వాళ్ళు budget కోసం మాట్లాడాలి" + more + " ఆజ్ కీ meeting మే హమ్"), "witness": True, "writes": {"te"}, "untimed": True}
    mixed = latin + " inka chala pani undi manaku andaru repu udayam tondaraga ravali ani chepparu aaj ki meeting mein hum"
    words, rows = pipeline.consensus({"a": voter(mixed), "b": voter(mixed), "s": switch, "u": one_script}, [0.0, 30.0])
    assert rows[0]["pass"] == "s" and words[-1]["text"] == "हम", (rows, [w["text"] for w in words])
    words, rows = pipeline.consensus({"a": voter(mixed), "b": voter(mixed), "s": {**switch, "words": switch["words"][:-4]}, "u": one_script}, [0.0, 30.0])
    assert rows[0]["pass"] == "u", rows  # no change of script heard: Bodhan writes
    # In a recording that also holds Hindi the main engine writes Telugu talk in Hindi letters: with the timed writer in Telugu,
    # Bodhan still writes it. Hindi talk that Bodhan alone wrote in Telugu letters stays with the others.
    in_hindi = voter("ई रोजु meeting लो मनम् budget गुरिंचि माट्लाडालि")
    words, rows = pipeline.consensus({"a": in_hindi, "b": in_hindi, "s": telugu, "u": {**untimed, "untimed": True}}, [0.0, 30.0])
    assert rows[0]["pass"] == "u", rows
    words, rows = pipeline.consensus({"a": in_hindi, "b": in_hindi, "s": hindi, "u": {**untimed, "untimed": True}}, [0.0, 30.0])
    assert rows[0]["pass"] in ("a", "b"), rows
    # And Hindi that one decode has in Telugu letters and one in Latin is Bodhan's to write where the timed writer hears Hindi.
    in_latin, in_telugu = voter("aaj ki meeting mein hum budget par baat karenge"), voter("ఆజ్ కీ meeting మే హమ్ budget పర్ బాత్ కరేంగే")
    words, rows = pipeline.consensus({"a": in_latin, "b": in_telugu, "s": hindi, "u": {**hindi, "writes": {"te", "hi"}, "untimed": True}}, [0.0, 30.0])
    assert rows[0]["pass"] == "u", rows
    # Script runs: a stray word in the other script is no switch; a real switch sits between the two runs.
    run = lambda text, t0=0.0: [{"text": x, "start": t0 + i, "end": t0 + i + 0.8} for i, x in enumerate(text.split())]
    assert script_runs(run("ఈ రోజు లో मैं మనం గురించి")) == [(0.0, "te")]
    assert script_runs(run("ఈ రోజు లో మనం") + run("आज की meeting में हम", 10.0)) == [(0.0, "te"), (6.9, "hi")]
    assert script_runs(run("only english here")) == []
    # A pass whose window failed has no vote there: its silence must not outvote the one pass that heard speech.
    words, rows = pipeline.consensus({"a": voter("only this pass decoded the block"), "b": voter("", spans=()), "c": voter("", spans=())}, [0.0, 30.0])
    assert len(words) == 6 and rows[0]["voters"] == 1 and not any(w["support"] for w in words)
    # Nor does a pass that skipped the talk: two passes with three words must not outvote one with the full sentence.
    full = "they said the retention bonus comes after six months and one more after that for everyone in the team"
    words, rows = pipeline.consensus({"a": voter(full), "b": voter("ok so yeah"), "c": voter("ok so yeah")}, [0.0, 30.0])
    assert len(words) == len(full.split()) and rows[0]["voters"] == 1, rows
    words, rows = pipeline.consensus({"a": voter("salary hike is ten percent"), "b": voter("salary hike is twenty percent")}, [0.0, 30.0])
    doubt = [w for w in words if not w["support"]]
    assert [w["text"] for w in doubt] in (["ten"], ["twenty"])  # the disputed number is flagged
    assert {doubt[0]["text"], doubt[0]["other"]} == {"ten", "twenty"}  # and carries what the other decode heard
    assert [w["text"] for w in pipeline.numbers(words)][-1] == "percent"
    figures = "eleven ग्यारह पच्चीस डेढ़ పదకొండు ఇరవై 4.5 पचीस".split()  # the last is a spelling the list does not have
    assert [w["text"] for w in pipeline.numbers(timed(" ".join(figures) + " बात meeting చెప్పారు do"))] == figures
    # Two decodes differ on a word: a third is asked, once.
    assert rows[0]["disputed"] == 1 and pipeline.unsettled([{**rows[0], "speech": 20}]) == [(0.0, 30.0)]
    assert not pipeline.unsettled([{**rows[0], "speech": 20, "decodes": 3}])
    # after a single full decode: a routed block most of whose words stand alone, and talk without words, are asked again
    block = lambda a, b, sure: {"start": a, "end": b, "speech": 20, "confirmed": sure, "routed": True}
    said, talk = [{"text": "x", "start": float(s), "end": s + 1.0} for s in range(100) if not 70 <= s < 75], np.ones(1000, bool)
    assert pipeline.doubtful(said, [block(0.0, 30.0, 0.9), block(30.0, 60.0, 0.5), block(60.0, 100.0, 0.9)], talk, 0.1) == [(30.0, 60.0), (70.0, 75.0)]
    # The fullest decode is kept, but where it has a word nobody else has and two others agree on another, theirs is written.
    whole = "we said the money is now in the bank so we are good for the rest of quarter and that is the most important thing for all of us here today"
    twice = whole.replace("quarter", "twenty seven")
    words, rows = pipeline.consensus({"a": voter(whole), "b": voter(twice.replace(" for all of us here today", "")),
                                      "c": voter(twice.replace("we said the money is now ", ""))}, [0.0, 30.0])
    assert rows[0]["pass"] == "a" and " ".join(w["text"] for w in words) == twice and all(w["support"] for w in words), [w["text"] for w in words]
    assert [w["start"] for w in words] == sorted(w["start"] for w in words)
    # Words the kept decode dropped come back when two others have them in the same place.
    dropped = twice.replace("in the bank ", "")
    words, rows = pipeline.consensus({"a": voter(dropped + " and more is said here by the first one only"), "b": voter(twice), "c": voter(twice)}, [0.0, 30.0])
    assert rows[0]["pass"] in "bc" or " ".join(w["text"] for w in words).startswith(twice), " ".join(w["text"] for w in words)
    got = pipeline._disputes([2, 2, 2, 2], {"b": [0, 1, 4, 5], "c": [0, 1, 4, 5]}, {"b": list("abxycd"), "c": list("abxycd")}, list("abcd"))
    assert got == [(None, 2, 2, {("x", "y"): [("b", 2, 4), ("c", 2, 4)]})], got
    words, rows = pipeline.consensus({"a": voter("so uh we are good"), "b": voter("so um we are good")}, [0.0, 30.0])
    assert rows[0]["disputed"] == 0 and not any("other" in w for w in words)  # a filler against a filler is not a second reading
    assert marked([{"text": "of", "support": 1}, {"text": "quarter", "support": 0, "other": "twenty seven"}, {"text": "uh", "support": 0},
                   {"text": "so", "support": 2}, {"text": "hmm", "support": 0}]) == "of *quarter uh* so *hmm*"
    assert other_readings([{"text": "of", "support": 1, "start": 0.0}, {"text": "quarter", "support": 0, "other": "twenty seven", "start": 1.0},
                           {"text": "uh", "support": 0, "start": 1.5}, {"text": "so", "support": 2, "start": 2.0}]) == [(1.0, "quarter uh", "twenty seven")]
    assert pipeline.shared(timed("the money is in the bank"), timed("so now money is in bank today")) == 4
    assert sample_windows(timed("a b c"), 100.0) == [(0.0, 100.0)]
    assert fitting({"hindi": [90, 80, 85, 88], "telugu": [30, 25, 28, 20], "english": [40, 41, 39, 38]}) == ["hindi"]
    assert fitting({"hindi": [37, 44, 67, 42], "telugu": [19, 33, 35, 51], "english": [5, 12, 23, 29]}) == ["hindi", "telugu"]  # measured, mixed file
    assert fitting({"hindi": [90, 80, 12, 9], "telugu": [10, 8, 70, 75], "english": [20, 18, 20, 18]}) == ["hindi", "telugu"]  # two parts, two languages
    assert fitting({"hindi": [90, 80, 85, 88], "telugu": [10, 8, 12, 9], "english": [60, 70, 66, 61]}) == ["hindi", "english"]  # half as many and more
    spread = sample_windows([{"start": t} for t in (10.0, 11.0, 500.0, 501.0, 502.0, 900.0)], 1200.0)
    assert len(spread) == 4 and spread[1][0] <= 500.0 < spread[1][1] and all(b - a == 45.0 for a, b in spread), spread
    # Another engine confirms words but is never the text; a block nobody confirms is queued for another decode.
    words, rows = pipeline.consensus({"w": {**voter(full), "witness": True}, "a": voter(full)}, [0.0, 30.0])
    assert rows[0]["pass"] == "a" and rows[0]["confirmed"] == 1.0 and not pipeline.unsettled(rows)
    # Two decodes that time a sentence on different sides of a block border: joined at shared words, it is written
    # once, whichever decode comes first (a cut by time would write four words twice, or lose them).
    line = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen".split()
    def spoken(before):  # `before` words fall ahead of the border at 30 s
        times = [30.0 - before + i for i in range(before)] + [30.5 + i for i in range(16 - before)]
        return [{"text": w, "start": t, "end": t + 0.3} for w, t in zip(line, times)]
    early, late = spoken(10), spoken(6)
    a, b = pipeline._seam(early, late, 10, 6, 30.0)
    assert [w["text"] for w in early[:a] + late[b:]] == line, (a, b)
    a, b = pipeline._seam(late, early, 6, 10, 30.0)
    assert [w["text"] for w in late[:a] + early[b:]] == line, (a, b)
    assert pipeline._seam(early, timed("nothing in common here at all", 28.0), 10, 3, 30.0) == (10, 3)
    assert pipeline._seam(early, late, 10, 6, 30.0, floor=12)[0] > 12  # a join never ends a stretch before it begins
    # Three blocks, the middle one from another decode: every word once, in order, times never running back.
    story = " ".join(f"{a}{b}{c}" for a in "bdfgk" for b in "lmnr" for c in "st")  # 40 different words
    def told(shift):
        return [{"text": w, "start": 2.0 * i + shift, "end": 2.0 * i + shift + 0.4} for i, w in enumerate(story.split())]
    edge = {"a": {"words": told(0.0), "spans": [[0.0, 20.0], [50.0, 80.0]]}, "b": {"words": told(3.0), "spans": [[20.0, 50.0]]},
            "c": {"words": told(-3.0), "spans": [[0.0, 80.0]]}}
    words, rows = pipeline.consensus(edge, [0.0, 20.0, 50.0, 80.0])
    assert [w["text"] for w in words] == story.split(), [w["text"] for w in words]
    assert all(x["start"] <= y["start"] for x, y in zip(words, words[1:])) and words[0]["start"] >= 0
    # Words a decode timed before 0 s or after the end are still in the text (the first and last blocks take them).
    late_end = {"a": voter("so that is all we have for today thank you everyone"), "b": voter("so that is all we have for today thank you everyone")}
    for word in late_end["a"]["words"][-3:] + late_end["b"]["words"][-3:]:
        word["start"], word["end"] = word["start"] + 40.0, word["end"] + 40.0
    for word in late_end["a"]["words"][:2] + late_end["b"]["words"][:2]:
        word["start"], word["end"] = word["start"] - 5.0, word["end"] - 5.0
    words, rows = pipeline.consensus(late_end, [0.0, 30.0])
    assert len(words) == 11 and words[0]["start"] == 0.0, [(w["text"], w["start"]) for w in words]
    # A block where every decode of the main engine is thin still gets its text: the other engine alone never writes it.
    busy = np.ones(3000, dtype=bool)
    words, rows = pipeline.consensus({"a": voter("only three words"), "w": {**voter(full), "witness": True}}, [0.0, 30.0], busy, 0.01)
    assert [w["text"] for w in words] == ["only", "three", "words"] and pipeline.thin(rows) == [(0.0, 30.0)], rows
    # The kept decode skipped a sentence that others have: it is written from the timed writer, marked as heard by one only.
    # A reading that loops fills nothing, a silent stretch stays empty, and what no reading has is reported.
    line = [{"text": w, "start": 1.0 * i, "end": 1.0 * i + 0.5} for i, w in enumerate("మనం రేపు ఉదయం అక్కడికి వెళ్ళి వాళ్ళతో కూర్చుని మాట్లాడి డబ్బులు తీసుకొని ఇంటికి వద్దాం".split())]
    gap = line[:4] + line[9:]
    decodes = {"a": {"words": gap, "spans": [[0.0, 12.0]]}, "s": {"words": line, "spans": [[0.0, 12.0]], "witness": True, "writes": ("te",)}}
    full_line = [w["text"] for w in line]
    written = pipeline._filled(gap, decodes, busy, 0.01)
    assert [w["text"] for w in written][:12] == full_line and {w["support"] for w in written[4:9]} == {0}, written
    assert pipeline._filled(gap, decodes, np.zeros(3000, dtype=bool), 0.01) == gap
    talking = np.ones(1200, dtype=bool)
    talking[500:850] = False  # talk up to 5 s and from 8.5 s on: a word put at 6.5 s was made up
    assert [w["start"] for w in pipeline._filled(gap, decodes, talking, 0.01)][4:8] == [4.0, 5.0, 8.0, 9.0]
    late = {**decodes, "s": {**decodes["s"], "words": [{**w, "start": w["start"] + 4.0, "end": w["end"] + 4.0} for w in line]}}
    assert pipeline._filled(gap, late, busy[:1200], 0.01) == gap  # the four words before the hole, said once, stand once
    twice = {**decodes, "a": voter(" ".join(full_line)), "b": voter(" ".join(full_line))}
    for name in "ab":
        twice[name]["words"] = [dict(w) for w in gap]
    assert [w["text"] for w in pipeline.consensus(twice, [0.0, 30.0], busy[:1200], 0.01)[0]] == full_line
    looped = {**decodes, "s": {**decodes["s"], "words": [{**w, "text": "జై"} for w in line for _ in range(4)]}}
    assert pipeline._filled(gap, looped, busy[:1200], 0.01) == gap and pipeline.holes(gap, busy[:1200], 0.01) == [(3.5, 9.0)]
    # The timed writer caught three words of a block, too few to vote: they still name the script, and Bodhan writes it.
    hindi = " ".join(["यह बात उन लोगों को कल शाम तक साफ बता देनी चाहिए"] * 2)
    talk = {"a": voter(hindi), "b": voter(hindi), "s": {**voter("మనం రేపు ఉదయం"), "witness": True, "writes": ("te",)},
            "u": {**voter(" ".join(full_line)), "witness": True, "untimed": True, "writes": ("te", "hi")}}
    words, rows = pipeline.consensus(talk, [0.0, 30.0], busy, 0.01)
    assert rows[0]["pass"] == "u", rows
    rows = [{"start": 0.0, "end": 30.0, "speech": 20, "voters": 2, "confirmed": 0.9}, {"start": 30.0, "end": 60.0, "speech": 20, "voters": 2, "confirmed": 0.5},
            {"start": 60.0, "end": 90.0, "speech": 20, "voters": 1, "confirmed": 0.0}, {"start": 90.0, "end": 120.0, "speech": 1, "voters": 0, "confirmed": 0.0}]
    assert pipeline.unsettled(rows) == [(30.0, 90.0)]
    # Repairs: context in front, a minimum length, neighbours joined, and different audio every round, also at the
    # very start, where the context that cannot go in front goes behind.
    assert pipeline.repair_windows([(600.0, 630.0), (700.0, 760.0)], 45.0) == [(465.0, 760.0)]
    assert pipeline.repair_windows([(600.0, 630.0)], 90.0) == [(420.0, 630.0)]
    assert [pipeline.repair_windows([(10.0, 40.0)], before) for before in pipeline.REPAIR_CONTEXT] == [[(0.0, 165.0)], [(0.0, 210.0)], [(0.0, 140.0)], [(0.0, 180.0)], [(0.0, 150.0)]]
    assert len({pipeline.repair_windows([(100.0, 130.0)], before)[0] for before in pipeline.REPAIR_CONTEXT}) == 5

    # Words take the speaker who is active at their time; a second active voice marks overlap.
    probs = np.zeros((1000, 2), dtype=np.float32)
    probs[:500, 0], probs[400:, 1] = 0.9, 0.9
    sample = [{"text": w, "start": t, "end": t + 0.4} for w, t in (("a", 1.0), ("b", 1.5), ("c", 4.2), ("d", 8.0), ("e", 8.5))]
    speakers.assign(sample, {"stride": 0.01, "probs": probs})
    assert [w["speaker"] for w in sample][:2] == [0, 0] and [w["speaker"] for w in sample][3:] == [1, 1]
    assert sample[2]["overlap"] and not sample[0]["overlap"]
    assert [len(t["words"]) for t in speakers.turns(sample)] == [2, 1, 2]  # same speaker and close in time = one turn
    # A word in a silent frame takes its neighbour's speaker, a one-word flicker inside a turn is that turn's, and a clear
    # short reply of somebody else keeps its name. Of two voices equally loud the one already talking has the word.
    flicker = [{"text": w, "start": t, "end": t + 0.2} for w, t in (("a", 1.0), ("b", 1.3), ("c", 1.6), ("d", 1.9), ("e", 2.2))]
    probs = np.zeros((1000, 2), dtype=np.float32)
    probs[:160, 0], probs[160:185, 1], probs[215:, 0] = 0.9, 0.6, 0.9
    speakers.assign(flicker, {"stride": 0.01, "probs": probs})
    assert [w["speaker"] for w in flicker] == [0, 0, 0, 0, 0], [w["speaker"] for w in flicker]
    probs[150:190] = 0.0, 0.9
    speakers.assign(flicker, {"stride": 0.01, "probs": probs})
    assert [w["speaker"] for w in flicker] == [0, 0, 1, 0, 0], [w["speaker"] for w in flicker]
    probs[150:190] = 0.9, 0.9
    speakers.assign(flicker, {"stride": 0.01, "probs": probs})
    assert [w["speaker"] for w in flicker] == [0, 0, 0, 0, 0], [w["speaker"] for w in flicker]

    # Two people at once: near overlaps are one stretch, a blip is none, a long one is cut; each voice gets the speaker
    # whose activity its loudness follows.
    probs = np.zeros((6000, 2), dtype=np.float32)
    probs[:, 0] = 0.9
    for a, b in ((100, 200), (250, 300), (1000, 1020), (2000, 3500)):
        probs[a:b, 1] = 0.9
    assert np.allclose(voices.overlaps(probs, 0.01), [(1.0, 3.0), (20.0, 32.0), (32.0, 35.0)]), voices.overlaps(probs, 0.01)
    assert not voices.overlaps(probs[:, :1], 0.01)
    probs = np.zeros((400, 2), dtype=np.float32)
    probs[:250, 0], probs[150:, 1] = 0.9, 0.9
    hum = np.sin(np.arange(4 * 16000) / 5).astype(np.float32)
    first, second = hum * (np.arange(len(hum)) < 2.5 * 16000), hum * (np.arange(len(hum)) >= 1.5 * 16000)
    assert voices.whose([first, second], probs, 0.01) == (0, 1) and voices.whose([second, first], probs, 0.01) == (1, 0)
    assert voices.whose([hum, hum], probs, 0.01) is None
    # What both readers heard is written, voice after voice, the one that was talking first; a voice that only one
    # reader heard, or less than stood there, changes nothing. With the other silent, one voice must add words.
    at = lambda text, start: [{"text": w, "start": start + i, "end": start + i + 0.5} for i, w in enumerate(text.split())]
    base = [{**w, "speaker": 1, "support": 2} for w in at("మేము రేపు వస్తాము అక్కడ చూద్దాం మరి", 0.0)]
    rows = [{"start": 1.8, "end": 4.8, "from": 0.3, "at": 0.0, "to": 6.0, "speaker": 0}, {"start": 1.8, "end": 4.8, "from": 0.3, "at": 7.0, "to": 13.0, "speaker": 1}]
    heard = at("మీరు వెళ్ళండి", 2.0) + at("వస్తాము అక్కడ చూద్దాం", 9.0)
    ready = voices.read(rows, heard, ["మీరు వెళ్లండి హా", "వస్తాము అక్కడ చూద్దాం"])
    assert [w["text"] for w in ready[0]["words"]] == ["మీరు", "వెళ్లండి"] and ready[1]["words"][0]["start"] == 2.3, ready
    got = voices.woven(base, ready)
    assert " ".join(w["text"] for w in got) == "మేము రేపు వస్తాము అక్కడ చూద్దాం మీరు వెళ్లండి మరి", [w["text"] for w in got]
    assert [w["speaker"] for w in got] == [1, 1, 1, 1, 1, 0, 0, 1]
    cues = [line for line in render_srt(got, {}).splitlines() if "-->" in line]
    assert len(cues) == 3 and cues == sorted(cues), cues
    # A word on the border that also stands outside the overlap is written once.
    ready[1]["words"].append({"text": "మరి", "start": 4.7, "end": 4.75})
    assert voices.woven(base, ready) == got
    # A word of the transcript just inside the border that a voice has just outside it stays, and so do a third person's words.
    ready[1]["words"][-1] = {"text": "రేపు", "start": 1.7, "end": 1.75}
    late = [{**w, "start": 1.6, "end": 2.1} if w["text"] == "రేపు" else w for w in base]
    assert sum(w["text"] == "రేపు" for w in voices.woven(late, ready)) == 1
    third = {"text": "సరే", "start": 3.2, "end": 3.4, "speaker": 2, "support": 2}
    assert third in voices.woven(sorted([*base, third], key=lambda w: w["start"]), ready)
    assert voices.woven(base, voices.read(rows, heard, ["", "వస్తాము అక్కడ చూద్దాం"])) == base
    assert voices.woven(base, voices.read(rows, heard, ["మీరు", "చూద్దాం"])) == base
    more = voices.read(rows, [{**w, "start": 8.7 + 0.7 * i, "end": 9.2 + 0.7 * i} for i, w in enumerate(at("వస్తాము నేను అక్కడ చూద్దాం", 0.0))], ["", "వస్తాము నేను అక్కడ చూద్దాం"])
    assert " ".join(w["text"] for w in voices.woven(base, more)) == "మేము రేపు వస్తాము నేను అక్కడ చూద్దాం మరి", more

    assert "Hindi in Devanagari, Telugu in Telugu script and English in Latin script" in prompt_for(["hindi", "telugu", "english"])
    assert prompt_for(["english"]).startswith("Audio transcription.") and "Context terms: ESOP." in prompt_for(["hindi"], ["ESOP"])
    # A Telugu and a Hindi sentence in one block: SraVaani writes the block for its run of Telugu; the Hindi beside it
    # comes from the engines that write Hindi, where two of them agree against it.
    tel, hin = "నేను రేపు ఆఫీసుకి వస్తాను", "मैं कल सुबह दफ्तर जाऊंगा और काम करूंगा"
    both = {"a": {"words": timed(f"{romanise(tel)} {hin}"), "spans": [[0.0, 30.0]]}, "b": {"words": timed(f"{romanise(tel)} {hin}"), "spans": [[0.0, 30.0]]},
            "sravaani": {"words": timed(f"{tel} {hin.replace('दफ्तर', 'बिस्तर')}"), "spans": [[0.0, 30.0]], "witness": True, "writes": ("te",)}}
    words, rows = pipeline.consensus(both, [0.0, 30.0])
    assert rows[0]["pass"] == "sravaani" and " ".join(w["text"] for w in words) == f"{tel} {hin}", " ".join(w["text"] for w in words)

    # Which language: another one only when it is clearly heard; a doubtful or an Indian one keeps the usual three.
    assert recognised({"es": 0.97, "pt": 0.02}) == ["spanish", "english"] and recognised({"es": 0.4, "hi": 0.3}) == USUAL
    assert recognised({"en": 0.95}) == recognised({"ta": 0.9}) == recognised({}) == USUAL
    assert unexpected({"ta": 0.9}) == "ta" and not any(unexpected(x) for x in ({"ta": 0.4}, {"te": 0.9}, {"es": 0.9}, {}))
    assert talk_windows(None, 0.01, 50.0) == [(0.0, 30.0), (30.0, 50.0)] and len(talk_windows(None, 0.01, 3600.0)) == 6
    assert skeleton("café") == skeleton("cafe") and skeleton("привет") and skeleton("привет") != skeleton("пока")

    # Sounds take their place among the words, under whoever is talking; one far from all talk stands alone.
    talk = [{"text": "that", "start": 1.0, "end": 1.2, "speaker": 1, "support": 1}, {"text": "one", "start": 1.3, "end": 1.5, "speaker": 1, "support": 1}]
    shown = with_sounds(talk, [{"start": 1.25, "end": 1.9, "sound": "laughs"}, {"start": 60.0, "end": 100.0, "sound": "music"}])
    assert [w["text"] for w in shown] == ["that", "[laughs]", "one", "[music, 40 s]"] and [w["speaker"] for w in shown] == [1, 1, 1, None]
    # Feelings: a long turn is judged in pieces, and a turn is marked only when a feeling is likely enough over all of it.
    long_turn = speakers.turns([{"text": "a", "start": i * 0.5, "end": i * 0.5 + 0.4, "speaker": 1} for i in range(60)] + [{"text": "b", "start": 40.0, "end": 41.0, "speaker": 0}])
    cut = feelings.pieces(long_turn)
    assert cut[0][0] == 0.0 and cut[-1][1] == 29.9 and all(feelings.SHORTEST <= b - a <= feelings.LONGEST for a, b in cut), cut
    kept = [{"start": 0.0, "end": 10.0, "likely": {"happy": 0.9, "neutral": 0.1}}, {"start": 10.0, "end": 12.0, "likely": {"happy": 0.1, "neutral": 0.9}},
            {"start": 20.0, "end": 30.0, "likely": {"happy": 0.1, "neutral": 0.9}}]
    if neural.THERE:  # what neural.Graph writes is what ONNX Runtime reads: a convolution, its bias, a norm
        import onnxruntime
        graph, x, weight = neural.Graph(), np.random.default_rng(0).standard_normal((1, 4, 1, 700)).astype(neural.HALF), np.random.default_rng(1).standard_normal((600, 4))
        out = graph.norm(graph.conv(graph.end(11, "x", x.shape), weight, np.ones(600)), np.full(600, 2.0), np.zeros(600))
        graph.end(12, graph.Identity(out, to="out"), (1, 600, 1, 700))
        with tempfile.TemporaryDirectory() as folder:
            graph.save(Path(folder))
            got = onnxruntime.InferenceSession(Path(folder) / "graph.onnx", providers=["CPUExecutionProvider"]).run(None, {"x": x})[0][0, :, 0]
        want = weight @ x[0, :, 0] + 1
        want = 2 * (want - want.mean(0)) / want.std(0)
        assert np.abs(got - want).max() < 0.05, np.abs(got - want).max()
    room = feelings.rooms({7: 50, 8: 599, 9: 400, 10: 150, 11: 60})
    assert room == [[(8, 0, 599)], [(9, 0, 400), (10, 400, 550), (7, 550, 600)], [(11, 0, 60)]], room  # full, and nothing over another
    assert [feelings.feeling(kept, *x) for x in ((0.0, 12.0), (9.0, 12.0), (20.0, 30.0), (40.0, 41.0))] == ["happy", None, None, None]
    # A chain that resumes too early hears the last sentences again: they stand once. A repair's lead-in is not its own.
    heard = [{"text": "klmnprst"[i % 8] + "o" + "klmnprst"[i // 8] + "a", "start": float(i), "end": i + 0.5} for i in range(60)]
    late_part = [{**w, "start": w["start"] + 15, "end": w["end"] + 15} for w in heard[30:]]
    assert pipeline.resaid(heard[:45], late_part) == (30, 15) and pipeline.resaid(heard[:30], late_part) is None
    assert pipeline.resaid(heard[:10] + heard[:45], heard[:10] + late_part[20:]) is None  # one phrase of it again is talk

    class Resumes:
        def __init__(self): self.answers = [(heard[:45], "loop"), (late_part, "end")]
        def transcribe(self, *_, **__):
            words, stopped = self.answers.pop(0)
            return {"words": words, "stopped": stopped}
    whole = pipeline.run_pass(Resumes(), np.zeros(75 * 16000, dtype=np.float32), "", 75.0, None, 0.08, log=lambda *_: None)["words"]
    assert [w["text"] for w in whole] == [w["text"] for w in heard], len(whole)

    # Without the model's answer the feelings step fails cleanly: nothing is kept that a later run would take for one.
    with tempfile.TemporaryDirectory() as folder, mock.patch.object(child.subprocess, "Popen", lambda _, popen=subprocess.Popen, **more: popen([sys.executable, "-c", ""], **more)):
        try:
            feelings.judged(Path("x.wav"), [[0.0, 5.0]], Path(folder) / "feelings.json")
        except RuntimeError:
            assert not list(Path(folder).iterdir())
        else:
            raise AssertionError("a feelings step without an answer went unnoticed")
    # An engine that ends without an answer has failed; one that is not needed after all is gone at once.
    try:
        child.Helper("child").tell(["anything"]).answer()
    except RuntimeError as why:
        assert str(why).startswith("it stopped (exit 0)")
    else:
        raise AssertionError("an engine without an answer went unnoticed")
    spare = child.Helper("child")
    spare.dismiss()
    for windows in (False, True):  # there the pipe of a dead engine gives another error
        dead = child.Helper("child")
        dead.process.wait()
        if windows:
            dead.process.stdin.close()
            dead.process.stdin = mock.Mock(**{f"{what}.side_effect": OSError(22, "Invalid argument") for what in ("write", "flush", "close")})
        try:
            dead.tell("x" * 100_000).answer(print)
        except RuntimeError as why:
            assert str(why).startswith("it stopped (exit 0)")
        else:
            raise AssertionError("an engine that was dead before its order went unnoticed")
    # An engine may tell parts of its answer as it goes, and may be told more while it works.
    parts, talker = [], "import json, sys\nsys.path.insert(0, sys.argv[1])\nfrom mixscribe import child\ncome = child.orders()\nwhile (order := come.get()) is not None:\n    print('Loading...')\n    print(json.dumps(order * 2), flush=True)\nprint(json.dumps('end'))"
    with mock.patch.object(child.subprocess, "Popen", lambda _, popen=subprocess.Popen, **more: popen([sys.executable, "-c", talker, str(Path(child.__file__).parent.parent)], **more)):
        assert child.Helper("child").tell(1).tell(2).answer(parts.append) == "end" and parts == [2, 4], parts
    assert spare.process.returncode is not None
    # A sound goes to the voice heard in it, not to the nearest speaker; between two speakers it is nobody's.
    diar = {"stride": 0.5, "probs": np.array([[0.9, 0.0]] * 4 + [[0.0, 0.9]] * 2 + [[0.0, 0.0]] * 4)}
    assert [speakers.voice_at(diar, *x) for x in ((0.0, 1.0), (2.0, 2.4), (3.5, 4.5), (9.0, 9.5))] == [0, 1, None, None]
    two = [talk[0], {**talk[1], "start": 2.0, "end": 2.4, "speaker": 0}]
    laughs = [with_sounds(two, [{"start": 1.4, "end": 1.9, "sound": "laughs", "speaker": who}])[1]["speaker"] for who in (None, 0)]
    assert laughs == [None, 0], laughs
    # What another engine heard where no decode has a word is written, as a guess, and the block stays open; a word
    # only one engine hears in silence is not. A lone "Hello?" is kept although it is under a word a second.
    hello = [{"text": "hello", "start": 0.5, "end": 0.9}]
    heard_by = lambda *engines, quiet=None: pipeline.consensus(
        {"a": {"words": [], "spans": []}, **{f"w{i}": {"words": words, "spans": [[0.0, 20.0]], "witness": True} for i, words in enumerate(engines)}},
        [0.0, 20.0], quiet, 0.01)
    awake, silent = np.ones(2000, dtype=bool), np.zeros(2000, dtype=bool)
    (alone, rows), (both, _) = heard_by(hello, quiet=awake), heard_by(hello, hello, quiet=silent)
    assert [(w["text"], w["support"]) for w in alone] == [("hello", 0)] and pipeline.unsettled(rows) == [(0.0, 20.0)], (alone, rows)
    assert [(w["text"], w["support"]) for w in both] == [("hello", 1)] and not heard_by(hello, quiet=silent)[0] and not heard_by(hello)[0]

    class Hello:
        def transcribe(self, *_, **__):
            return {"words": hello, "stopped": "end"}
    assert pipeline.run_pass(Hello(), np.zeros(3 * pipeline.SR, dtype=np.float32), "", 180.0, None, 0.01, log=lambda *_: None)["words"] == hello
    receipt = {"confirmed_share": 0.0, "not_settled": [], "speech_but_few_words": [], "left_out": ["sounds"], "second_engine": "w"}
    empty = render_markdown([], [], [], "x", receipt, [{"engine": "w", "words": hello}])
    assert "**Not in this transcript:** sounds." in empty and "No talk was found." in empty and "most likely wrong: hello" in empty
    # The text names only the parts it has, keeps every word, and puts a long sound between the turns.
    said = [{"text": t, "start": float(i), "end": i + 0.5, "speaker": 1, "support": int(t not in ("40", "lakh", "rupees"))} for i, t in enumerate("we paid 40 lakh rupees to him".split())]
    said[2]["other"] = "14"
    shown = with_sounds(said, [{"start": 3.6, "end": 4.0, "sound": "laughs"}, {"start": 60.0, "end": 100.0, "sound": "music"}])
    receipt |= {"left_out": [], "not_settled": ["00:00-00:05"], "speech_but_few_words": ["00:30-00:40"]}
    turns, checks = page.lines(shown, {1: "Me"}, []), page.spots(shown, receipt, seconds)
    text = render_markdown(shown, turns, checks, "x", receipt, [{"engine": "w", "words": hello}])
    assert "**[00:00] Me:** we paid *40 lakh* [laughs] *rupees* to him" in text and "[01:00] [music, 40 s]" in text, text
    assert "- **00:00-00:05** hello" in text and "- 00:02 40 lakh / 14" not in text and "- 00:02 40 lakh rupees / 14" in text, text
    assert [c["why"] for c in checks] == ["comes out differently every time", "a number, another reading has 14", "someone talks, no words written"], checks
    plain = render_markdown(shown[:2], page.lines(shown[:2], {}, []), [], "x", {**receipt, "not_settled": []}, [])
    assert "##" not in plain and "After the talk" not in plain and "Speaker 1:** we paid" in plain, plain
    # Nothing said in a recording can end the page's data early, and the words come back out of it unchanged.
    evil = page.render(page.lines([{**said[0], "text": "</script><b>"}], {}, []), [], "a <b> title", "", [], 1.0, None)
    data = evil.split('type="application/json">')[1].split("</script>")[0]
    assert json.loads(data)["turns"][0]["words"][0][0] == "</script><b>" and "<title>a &lt;b&gt; title</title>" in evil
    assert "[laughs]" in render_srt(shown, {})
    flicker = np.zeros(250)
    flicker[50:100], flicker[103:120], flicker[200] = 0.9, 0.8, 0.99
    assert sounds.spans(flicker, 0.04) == [(2.0, 4.8, 0.9)]  # a short gap is bridged, a single frame is not a sound

    half_silent = np.concatenate([np.zeros(16000 * 10), np.full(16000 * 10, 0.01)]).astype(np.float32)
    quiet = sounds.muted(np.full((2 * sounds.FRAMES, 3), 0.9), half_silent)
    assert not quiet[:sounds.FRAMES].any() and quiet[sounds.FRAMES:].min() == 0.9  # digital silence is not music

    assert seconds("05:10") == 310 and seconds("1:02:03") == 3723
    # Near the start of a recording the extra decodes of `focus` would begin at 0 s more than once: each is made once.
    assert len(focus_plans(600.0, ["hp", "raw"], 8)) == 8 and focus_plans(30.0, ["hp", "raw"], 8) == [("hp", 0.0), ("raw", 0.0)]
    assert "None" not in render_srt([{"text": "hello", "start": 1.0, "end": 1.4, "speaker": None}], {})
    # A recording 40 dB too quiet comes out of the audio step at the standard level, in every variant (needs ffmpeg).
    import soundfile as sf
    # Every person's own track: each clip holds one person, no clip two languages, none is longer than Bodhan can read, and the
    # split voice stands where two talk at once.
    room = np.zeros(60 * audio.SR, np.float32) + 0.1
    talk = np.zeros((6000, 2))
    talk[100:4500, 0] = talk[2000:2300, 1] = talk[5000:5600, 1] = 1  # 0 talks for 44 s, 1 into it and then alone
    talk[5700:5710, 0] = 1  # a tenth of a second: dropped
    voice = {"from": 20.0 - voices.PAD, "at": 0.0, "to": 3.0 + 2 * voices.PAD, "speaker": 0}
    other = {**voice, "at": voice["to"] + 1, "to": 2 * voice["to"] + 1, "speaker": 1}
    both = np.concatenate([np.full(int(6 * audio.SR), 0.5, np.float32), np.zeros(audio.SR, np.float32), np.full(int(6 * audio.SR), -0.5, np.float32)])
    clips, rows = tracks.cut(room, talk, 0.01, [voice, other], both)
    assert [row["speaker"] for row in rows] == [0, 0, 1] and all(len(clip) <= (tracks.LONGEST + tracks.GAP) * audio.SR + 1 for clip in clips)
    assert abs(sum(map(len, clips)) / audio.SR - (44.4 + 3.4 + 6.4 + 2 * tracks.GAP)) < 0.01
    first, reply = np.concatenate(clips[:2]), clips[2]
    assert abs((first > 0.4).mean() * len(first) / audio.SR - 3) < 0.05 and abs((reply < -0.4).mean() * len(reply) / audio.SR - 3) < 0.05 and first.min() == 0
    change = {0: [(0.0, "hi"), (30.0, "te")], 1: [(0.0, "te")]}
    _, rows = tracks.cut(room, talk, 0.01, [voice, other], both, change)
    assert [(row["speaker"], row["told"]) for row in rows] == [(0, "hi")] * (len(rows) - 2) + [(0, "te"), (1, "te")]
    assert all(b <= 30 or row["told"] == "te" for row in rows if row["speaker"] == 0 for _, a, b in row["pieces"])
    # SraVaani's words of a clip go back to where they were said; Bodhan's take those times, the others stand between them.
    pieces = [(0.0, 10.0, 12.0), (2.35, 20.0, 22.0)]
    heard = tracks.placed([{"speaker": 1, "pieces": pieces, "at": 0.0, "to": 4.35}, {"speaker": 0, "pieces": [(0.0, 11.0, 12.0)], "at": 4.35, "to": 5.35}],
                          [{"text": "मीटिंग", "start": 0.5, "end": 0.9}, {"text": "कल", "start": 2.45, "end": 2.8}, {"text": "हाँ", "start": 4.45, "end": 4.7}])
    assert [(w["text"], w["start"], w["speaker"]) for w in heard] == [("मीटिंग", 10.5, 1), ("हाँ", 11.1, 0), ("कल", 20.1, 1)]
    # Which turns are there to stay while clips are still being read: none of the same person's unread talk is near.
    talks = [{"speaker": who, "pieces": [(0.0, a, b)], "at": 0.0, "to": b - a} for who, a, b in ((0, 0.0, 2.0), (0, 3.0, 5.0), (1, 5.5, 6.0), (0, 9.0, 10.0))]
    known = {n: tracks.row_words(talks[n], "yes yes", []) for n in range(4)}
    stay = lambda *read: [(turn["speaker"], turn["start"]) for turn in tracks.settled(talks, {n: known[n] for n in read})]
    assert stay(0) == [] and stay(0, 1) == [(0, 0.0)] and stay(1, 2) == [(1, 5.5)] and stay(0, 1, 2, 3) == [(0, 0.0), (1, 5.5), (0, 9.0)], [stay(0), stay(0, 1), stay(1, 2), stay(0, 1, 2, 3)]
    words = tracks.timed("meeting तो कल है", [w for w in heard if w["speaker"] == 1], pieces)
    assert [w["support"] for w in words] == [1, 0, 1, 0] and words[0]["start"] == 10.0 and words[2]["start"] == 20.1 and 10.0 < words[1]["start"] < 20.1
    assert all(a["start"] <= b["start"] and a["start"] <= a["end"] for a, b in zip(words, words[1:])) and tracks.timed("", heard, pieces) == []
    assert [w["text"] for w in tracks.timed("अ......कुछ ..... है....", [], pieces)] == ["अ...", "कुछ", "है..."]
    for seen, out in (([1, 5, 5], []), ([5, 5, 5], [5]), ([1, 2, 3, 2, 3, 2, 3], [2]), ([1, 2, 1, 2, 1], [])):  # what came three times in a row does not come again
        assert bodhan_mlx.barred(seen, 3) == set(out)
    # "Ra m", "Ra m ya", "Ta mil" and "Ta mil Na du" are names: lifted when written out, not when another word comes of it, twice at most.
    expected = bodhan_mlx.Names([[0, 1], [0, 1, 2], [3, 4], [3, 4, 5, 6]], np.array([True, False, False, True, False, True, False]), 1.0)
    for said, lifted in (([0, 1, 5], 2), ([0, 1, 2, 3], 4), ([0, 2], 0), ([0, 1, 4], 0), ([3, 4, 5, 6, 0], 5), ([3, 4, 5, 0], 3), ([0, 1] * 3 + [5], 4)):
        place, total = expected.start, 0.0
        for token in said:
            place, more = expected.step(place, token)
            total += more
        assert total == lifted, (said, total, lifted)
    # The sentence of one stays whole when the other says yes into it, and nobody's words are lost.
    rows = [{"speaker": 0, "pieces": [(0.0, 0.0, 2.0)]}, {"speaker": 1, "pieces": [(0.0, 1.0, 1.5)]}, {"speaker": 0, "pieces": [(0.0, 9.0, 10.0)]}]
    assert [(w["text"], w["speaker"]) for w in tracks.woven(rows, ["a b c d", "yes", "later"], [])] == [("a", 0), ("b", 0), ("c", 0), ("d", 0), ("yes", 1), ("later", 0)]
    say = lambda text, person: [{"text": w, "start": float(n), "end": n + 0.5, "speaker": person} for n, w in enumerate(text.split())]
    assert tracks.languages(say("बात नहीं हुई है", 0) + say("ఇది మన ఇల్లు కదా", 1), ["te", "hi"]) == {0: [(0.0, "hi")], 1: [(0.0, "te")]}
    assert tracks.languages(say("बात नहीं हुई है", 0) + say("yes okay fine", 1), ["te", "hi"]) == {0: [(0.0, "hi")], 1: []}
    # What the page needs to know of such a transcript.
    said = [{"start": float(n), "support": n % 2} for n in range(10)]
    assert tracks.blocks(said, [0.0, 10.0, 20.0], np.ones(2000, bool), 0.01)[0] == {"start": 0.0, "end": 10.0, "speech": 10.0, "pass": "tracks", "agreement": 0.5,
                                                                                      "confirmed": 0.5, "words": 10, "voters": 2}
    with tempfile.TemporaryDirectory() as folder:
        rng = np.random.default_rng(0)
        quiet = Path(folder) / "quiet.wav"
        sf.write(str(quiet), (0.001 * rng.standard_normal(3 * audio.SR)).astype(np.float32), audio.SR, subtype="FLOAT")
        wavs = audio.prepare(quiet, Path(folder) / "work", ["raw", "hp"])
        assert abs(audio.level_report(audio.load(wavs["raw"]))["speech_db"] - audio.SPEECH_LEVEL_DB) < 1
        assert audio.level_report(audio.load(wavs["hp"]))["speech_db"] > -30 and 35 < float((Path(folder) / "work" / "gain_db.txt").read_text()) < 45
        assert page.small_copy(wavs["raw"])[4:8] == b"ftyp"  # the page's sound: this ffmpeg can write AAC
        # The clips come back from their file as they went in.
        rows = tracks.write(clips, [{"speaker": 0, "pieces": []} for _ in clips], Path(folder) / "tracks.wav")
        assert [len(c) for c in tracks.read(Path(folder) / "tracks.wav")] == [len(c) for c in clips] and rows[0]["at"] == 0 and rows[1]["at"] == rows[0]["to"]
        # A work folder belongs to one recording: the same one is taken up again, other settings drop the decodes,
        # another recording is refused.
        work = Path(folder) / "work"
        (work / "decode_raw@180.json").write_text("{}")
        with contextlib.redirect_stdout(io.StringIO()):  # claim says what it did; not wanted here
            assert claim(work, quiet, ["hindi"], [])["seconds"] == 0 and (work / "decode_raw@180.json").exists()  # an older folder is adopted
            (work / "run.json").write_text((work / "run.json").read_text().replace('"seconds": 0', '"seconds": 40'))
            assert claim(work, quiet, ["hindi"], [])["seconds"] == 40 and (work / "decode_raw@180.json").exists()
            assert claim(work, quiet, ["hindi"], ["ESOP"])["seconds"] == 0 and not (work / "decode_raw@180.json").exists() and wavs["raw"].exists()
        other = Path(folder) / "other.wav"
        sf.write(str(other), np.zeros(audio.SR, dtype=np.float32), audio.SR)
        try:
            claim(work, other, ["hindi"], ["ESOP"])
            raise AssertionError("another recording was let into the work folder")
        except SystemExit as refused:
            assert "another recording" in str(refused)
        # Of a folder every recording without a finished transcript is taken, a file named twice once; one that fails leaves the others their turn.
        calls = Path(folder) / "calls"
        for made in ("a.m4a", "b.MP4", "c.wav", "notes.txt", ".d.m4a", "c.mixscribe/transcript.json"):
            (calls / made).parent.mkdir(parents=True, exist_ok=True)
            (calls / made).touch()
        assert [x.name for x in cli.recordings([str(calls), str(calls / "a.m4a")])] == ["a.m4a", "b.MP4"] and cli.recordings([str(calls / "c.wav")]) == [calls / "c.wav"]
        seen = []

        def one(args):
            seen.append(Path(args.file).name)
            if seen[-1] == "a.m4a":
                sys.exit("cannot be read")
            return calls
        with mock.patch.object(cli, "transcribe", one), mock.patch.object(cli, "ONE_AT_A_TIME", Path(folder) / "running"), contextlib.redirect_stdout(io.StringIO()):
            try:
                cli.transcribe_all(argparse.Namespace(file=[str(calls)], out=None, names=None, open=False))
                raise AssertionError("a recording without a transcript went unnoticed")
            except SystemExit as said:
                assert seen == ["a.m4a", "b.MP4"] and "a.m4a" in str(said) and "b.MP4" not in str(said)
        with mock.patch.object(cli, "ONE_AT_A_TIME", Path(folder) / "running"):  # a second run waits for the first, also when that one failed
            for _ in range(2):
                with contextlib.suppress(ValueError), cli.alone():
                    with open(Path(folder) / "running") as other:
                        assert not system.held(other), "two runs at the same time"
                    raise ValueError
        # The dictionary: a wrong word is put right in its place, everywhere or at one moment; only what is nobody's everyday word is learned for later.
        out = Path(folder) / "calls" / "c.mixscribe"
        mine = Path(folder) / "mine" / "names.txt"
        assert dictionary.add(["Asha", "Asha", "kuber  netis = Kubernetes"], mine) == ["Asha", "kuber netis = Kubernetes"] and dictionary.add(["Asha"], mine) == []
        assert dictionary.expected(mine) == ["Asha", "Kubernetes"] and dictionary.expected(Path(folder) / "none.txt") == []
        dictionary.add(["0:04 cut = kite"], out / dictionary.FIXES)
        say = lambda text, person=0: [{"text": w, "start": float(n), "end": n + 0.5, "speaker": person, "support": 0} for n, w in enumerate(text.split())]
        right = dictionary.fixed(say("cut the kuber netis, and cut cut.") + say("kuber") + say("netis", 1), *dictionary.fixes(out, mine))
        assert " ".join(w["text"] for w in right) == "cut the Kubernetes, and kite cut. kuber netis" and (right[2]["start"], right[2]["end"], right[2]["was"]) == (2.0, 3.5, "kuber netis,")
        assert dictionary.learned(["kuber netis = Kubernetes", "cut = kite", "0:04 cut = Kubernetes", "నేను = మేము"]) == ["kuber netis = Kubernetes", "Kubernetes"]
        assert dictionary.learned(["0:04 cut = Kubernetis", "0:04 Kubernetis = Kubernetes"]) == ["Kubernetes", "Kubernetes"] and dictionary.learned(["kuber netis = Kubernetis", "Kubernetis = Kubernetes"])[0] == "kuber netis = Kubernetes"
        (out / "old.html").write_text(page.render([{"start": 0.0, "end": 1.0, "speaker": 0, "name": "Asha", "words": []}, {"start": 1.0, "end": 2.0, "speaker": 1, "name": "Speaker 1", "words": []}], [], "t", "", [], 2.0, None), encoding="utf-8")
        assert page.names_in(out / "old.html") == {0: "Asha"} and page.names_in(out / "none.html") == {}
        (out / "bom.txt").write_bytes("\ufeffAsha".encode()); assert dictionary.add(["Asha", "Priya"], out / "bom.txt") == ["Priya"] and dictionary.lines(out / "bom.txt") == ["Asha", "Priya"]
        assert " ".join(w["text"] for w in dictionary.fixed(say("कुबेर नेटिस चलाओ"), [dictionary.parsed("कुबेर नेटिस = Kubernetes")])) == "Kubernetes चलाओ"
        put = lambda text, own, everywhere=(): " ".join(w["text"] for w in dictionary.fixed(say(text), list(map(dictionary.parsed, own)), list(map(dictionary.parsed, everywhere))))
        assert put("cut a kite", ["cut = kite", "0:00.00 kite = kit"]) == "kit a kite" and put("in York", ["York = New York"]) == "in New York"  # a second look at a place, and no word twice
        assert put("cut cut cut", ["0:01.00 cut = kite"]) == "cut kite cut" and put("cut cut", ["0:01 cut = kite"]) == "cut kite"
        assert put("kuber netis", ["Kubernetes = Cuban"], ["kuber = Cooper", "kuber netis = Kubernetis", "Kubernetis = Kubernetes"]) == "Cuban" and put("cut", ["cut = kite"], ["cut = Kat"]) == "kite"
        assert put('(cut) "cut", — cut।', ["cut = kite"]) == '(kite) "kite", — kite।' and put("C and C++", ["C++ = Rust"], ["E=mc²"]) == "C and Rust" and put("E is", [], ["E=mc²"]) == "E is" and dictionary.parsed("E=mc²") == (None, (), "E=mc²")
        assert dictionary.fixed(say("cut"), [dictionary.parsed("cut = kite")])[0]["support"] == 0 and page.lines(dictionary.fixed(say("cut"), [dictionary.parsed("cut = kite")]), {}, [])[0]["words"][0][2] == 0
        with mock.patch.object(finder, "MENU", Path(folder) / "Transcribe.workflow"), mock.patch.object(finder.subprocess, "run"):
            made = finder.install() / "Contents"
        flow = plistlib.loads((made / "document.wflow").read_bytes())
        script = flow["actions"][0]["action"]["ActionParameters"]["COMMAND_STRING"]
        assert plistlib.loads((made / "Info.plist").read_bytes())["NSServices"][0]["NSMenuItem"]["default"] == "Transcribe"
        assert '--open -- "$@"' in script and (not system.MAC or subprocess.run(["/bin/zsh", "-n", "-c", script]).returncode == 0)
    # A small copy gives back what was packed, to within a step of its scale, in the shape it had; what is not worth packing stays as it is.
    with tempfile.TemporaryDirectory() as folder, mock.patch.object(small, "HOME", Path(folder) / "models"):
        published = {"wide": np.random.default_rng(0).normal(size=(256, 1024)).astype(np.float32), "conv": np.random.default_rng(1).normal(size=(64, 64, 32)).astype(np.float32), "bias": np.linspace(0, 1, 8, dtype=np.float32) / 3,
                     "odd": np.random.default_rng(2).normal(size=(1000, 100)).astype(np.float32), "batch_norm.mean": np.full(4, 1e5, np.float32), "steps": np.arange(3)}
        mx.save_safetensors(str(Path(folder) / small.WEIGHTS), {name: mx.array(value) for name, value in published.items()})
        (Path(folder) / "config.json").write_text("{}")
        here = small.make("maker/model", Path(folder) / small.WEIGHTS)
        again = small.read(small.file(small.folder("maker/model"), "any.pt"))
        assert (here / "config.json").exists() and not list(small.HOME.glob("*.part")) and (here / small.WEIGHTS).stat().st_size < 0.4 * (Path(folder) / small.WEIGHTS).stat().st_size
        kept = {name: value for name, value in published.items() if name != "steps"}  # whole numbers are counters of the training
        assert set(again) == set(kept) and all(again[name].shape == value.shape and np.abs(np.array(again[name], np.float32) - value).max() < 0.05 for name, value in kept.items())
        for name in ("bias", "odd"):  # too small, or of a width that does not divide: half precision
            assert np.array_equal(np.array(again[name]), kept[name].astype(np.float16)), name
        assert np.array_equal(np.array(again["batch_norm.mean"]), kept["batch_norm.mean"]) and set(small.read(Path(folder) / small.WEIGHTS)) == set(published)
        earlier = Path(folder) / "earlier.pt"  # an earlier version's download of the sound model is used, not fetched again
        earlier.write_bytes(b"weights")
        with mock.patch.object(sounds, "EARLIER", earlier), mock.patch.object(sounds, "WEIGHTS_SHA256", sha256(b"weights").hexdigest()), mock.patch.object(sounds.urllib.request, "urlretrieve", side_effect=AssertionError), mock.patch.object(small, "make") as made:
            sounds.fetch()
        made.assert_called_once_with(sounds.MODEL, earlier)
        small.make("maker/half", Path(folder) / small.WEIGHTS, 16)
        assert all(np.array_equal(np.array(value, np.float32), kept[name] if "batch_norm" in name else kept[name].astype(np.float16)) for name, value in small.read(small.copy_of("maker/half") / small.WEIGHTS).items())
        small.make(denoise.WEIGHTS, Path(folder) / small.WEIGHTS, 16)
        code = "def hf_hub_download(repo_id, filename): return 0\nhf_hub_download = given\npath = hf_hub_download(repo_id=repo, filename='model_fp32.safetensors')"  # as the port calls it
        exec(code, asked := {"given": denoise.weights_file, "repo": denoise.WEIGHTS})
        assert asked["path"] == str(small.copy_of(denoise.WEIGHTS) / small.WEIGHTS)
    # The language of a clip: Core's word where it is sure, SraVaani's elsewhere; and a language nobody here writes is named when most of the talk is in it.
    shares = {1: {"te": 0.99}, 2: {"hi": 0.5}, 3: {"ta": 0.99}, 4: {"mr": 0.6, "te": 0.3}, 5: {"kn": 0.6, "te": 0.4}}
    core = mock.Mock(heard=lambda clips, codes: [max(((code, shares[int(clip[0])].get(code, 0.0)) for code in codes), key=lambda said: said[1]) for clip in clips])
    talk = lambda *kinds: [np.full(audio.SR * (n + 1), kind) for n, kind in enumerate(kinds)]
    assert bodhan.spoken_in(core, talk(1, 2, 3), ["hi", "hi", None], ["hi", "te"]) == (["te", "hi", "hi"], None)
    assert bodhan.spoken_in(core, talk(4, 2, 3, 3), [None] * 4, ["hi", "te"]) == (["te", "hi", "hi", "hi"], "ta")
    assert bodhan.spoken_in(core, talk(5), [None], ["hi", "te"])[0] == ["te"]  # between two languages it writes the likelier of its own
    print("selfcheck ok")
    return 0
