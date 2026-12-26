"""Whole real runs while other work shares this Mac. A run starts with SMALL GB spare, enough for the helpers; after its draft it is
held until BIG GB are spare, which the 30B model needs, and it is ended when less than FLOOR is left. Held time is not counted.
Usage: slot.py <name> [--quick] <T1 | sample ids ...>. --quick: mixscribe's light mode, which has no 30B step to wait for. T1 = the two 25-minute read files, into eval-data/long/runs/<name>-<clean|noisy>;
samples go to eval-data/diarbench/runs/<name>/<id>. A finished run is skipped, so it can be started again."""
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diarbench_run  # noqa: E402
from treemem import tree  # noqa: E402

SMALL, BIG, FLOOR, PATIENCE = float(os.environ.get("SLOT_START", 22)), 39.0, 11.0, float(os.environ.get("SLOT_WAIT", 5400))  # GB, GB, GB, seconds to wait for room
LOAD = 35.0  # nothing starts on a Mac busier than this


def spare() -> float:
    """What vm_stat says is free or can be freed at once, in GB (memory_pressure missed 100 GB of test phones on 24 Dec 2026)."""
    said = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", said)[1])
    return sum(int(re.search(rf"{name}:\s+(\d+)", said)[1]) for name in ("Pages free", "Pages speculative", "File-backed pages")) * page / 2 ** 30


def watched(item: dict, out: Path, wav: Path, quick: bool) -> dict:
    low, over, ended, held = [99.0], threading.Event(), [False], [0.0]
    draft = out / "transcript.html"

    def hold():
        """The run waits after its draft, before the 30B model is loaded, until there is room for it."""
        pids, since = tree(os.getpid())[1:], time.time()
        for pid in pids:
            os.kill(pid, signal.SIGSTOP)
        print(f"  {item['sample_id']}: draft after {draft.stat().st_mtime - began:.0f} s, held with {spare():.0f} GB spare", flush=True)
        while spare() < BIG and time.time() - since < PATIENCE:
            time.sleep(2)
        ended[0] = spare() < BIG
        held[0] = time.time() - since
        for pid in pids[::-1]:
            os.kill(pid, signal.SIGKILL if ended[0] else signal.SIGCONT)

    def watch():
        seen = quick or draft.exists()
        while not over.wait(0.3):
            if not seen and draft.exists():
                seen = True
                if spare() < BIG:
                    hold()
            low[0] = min(low[0], now := spare())
            if now < FLOOR:
                ended[0] = True
                for pid in tree(os.getpid())[1:][::-1]:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except OSError:
                        pass

    began = time.time()
    threading.Thread(target=watch, daemon=True).start()
    try:
        got = diarbench_run.run_one(item, out, diarbench_run.ROOT, wav, ("--quick",) if quick else ())
    finally:
        over.set()
    return {**got, "seconds": round(got["seconds"] - held[0], 1), "held": round(held[0]), "lowest_spare_gb": round(low[0], 1), "ended_for_memory": ended[0]}


def main() -> None:
    name, asked = sys.argv[1], [x for x in sys.argv[2:] if x != "--quick"]
    todo = []
    if "T1" in asked:
        long = diarbench_run.ROOT / "eval-data" / "long"
        todo += [({"sample_id": f"mixed_{v}", "seconds": 1514.8}, long / "runs" / f"{name}-{v}", long) for v in ("clean", "noisy")]
    known = {i["sample_id"]: i for lang in diarbench_run.LANGUAGES for i in diarbench_run.manifest()["languages"][lang]["tune"]}
    todo += [(known[x], diarbench_run.RUNS / name / x, diarbench_run.DATA / "audio") for x in asked if x != "T1"]
    for item, out, folder in todo:
        if (out / "transcript.json").exists():
            continue
        if out.exists():  # ended before: a run that starts from its leftovers would look too fast
            out.rename(out.with_name(f"{out.name}.ended-{time.time():.0f}"))
        since = time.time()
        while spare() < SMALL or os.getloadavg()[0] > LOAD:
            if time.time() - since > PATIENCE:
                sys.exit(f"no room: {spare():.0f} GB spare")
            time.sleep(3)
        got = watched(item, out, folder / f"{item['sample_id']}.wav", "--quick" in sys.argv)
        print(f"{item['sample_id']}: exit {got['exit']}, {got['seconds']:.0f} s for {item['seconds']:.0f} s of audio, peak {got['tree_peak_gb']} GB, "
              f"lowest spare {got['lowest_spare_gb']} GB, load {got['load']}{', ENDED FOR MEMORY' if got['ended_for_memory'] else ''}", flush=True)
        if got["exit"]:
            print((out / "run.log").read_text()[-1500:], flush=True)
            sys.exit(1)


if __name__ == "__main__":
    main()
