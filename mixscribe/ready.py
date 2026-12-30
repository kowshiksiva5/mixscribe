"""mixscribe setup: looks at what this computer has, says what is missing and how to get it, and fetches the models."""
import shlex
import shutil
import sys
from pathlib import Path

import httpx2
import mlx.core as mx
from huggingface_hub import auth_check, snapshot_download
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

from . import bodhan, denoise, engines, feelings, neural, small, sounds, speakers, sravaani, system, voices

# (what it does, repository, revision, its weights there, what else of it is needed, bits a number in the small copy)
SMALL = [
    ("word times", sravaani.MODEL, sravaani.REVISION, sravaani.PUBLISHED, {}, small.BITS),
    ("Hindi", bodhan.BODHAN, bodhan.BODHAN_REVISION, small.WEIGHTS, {"ignore_patterns": ["nemo/*"]}, small.BITS),
    ("Telugu", bodhan.FLEX, bodhan.FLEX_REVISION, small.WEIGHTS, {"allow_patterns": bodhan.FLEX_FILES}, small.BITS),
    ("feelings", feelings.MODEL, feelings.REVISION, small.WEIGHTS, {"allow_patterns": [small.WEIGHTS, "*.json"]}, small.BITS),
    ("two voices at once", voices.WEIGHTS, voices.WEIGHTS_REVISION, voices.PUBLISHED, {"allow_patterns": [voices.PUBLISHED]}, 16),
]
NOISE = ("noisy rooms", denoise.WEIGHTS, denoise.WEIGHTS_REVISION, denoise.PUBLISHED, {"allow_patterns": [denoise.PUBLISHED, "*.json"]}, 16)  # only the 30B model's way uses it
FULL = [("the 30B model", engines.NEMOTRON), ("which language", engines.WHISPER), ("Hindi beside other languages", engines.HINGLISH)]


def computes_on() -> str:
    if mx.default_device() != mx.gpu:
        return "the processor: it works, but takes longer than the recording"
    return "Apple's graphics chip" if mx.metal.is_available() else "the NVIDIA card"


def main(full: bool, engine: bool) -> int:
    print(f"computes on     {computes_on()}")
    missing = [] if shutil.which("git") else ["git, which fetches the code of two models: https://git-scm.com"]
    try:
        print(f"ffmpeg          {system.ffmpeg()}")
    except SystemExit as why:
        missing.append(str(why))
    closed, login = [], str(Path(sys.executable).with_name("hf"))
    login = shlex.quote(login) if not system.WINDOWS else login if " " not in login else f'"{login}"'
    for repo in (sravaani.MODEL, bodhan.BODHAN, bodhan.FLEX):
        try:
            auth_check(repo)
        except (GatedRepoError, RepositoryNotFoundError):
            closed.append(repo)
        except httpx2.HTTPError as why:
            missing.append(f"an answer from Hugging Face ({why})")
            break
    if closed:
        missing.append(f"{len(closed)} free model{'s' * (len(closed) > 1)} whose makers want you to agree to their terms:\n      1. make a free account on huggingface.co and run: {login} auth login{' (PowerShell wants an & and a space before it)' if login[0] == '"' else ''}\n"
                       + "\n".join(f"      {n}. open https://huggingface.co/{repo} and press Agree" for n, repo in enumerate(closed, 2)))
    if missing:
        print("\nStill needed, then run mixscribe setup again:\n" + "\n".join(f"  - {what}" for what in missing))
        return 1
    print(f"model           who talks when ({speakers.MODEL})", flush=True)
    snapshot_download(speakers.MODEL)
    for what, repo, revision, published, part, bits in SMALL + [NOISE] * full:
        print(f"model           {what} ({repo})", flush=True)
        small.fetch(repo, revision, published, bits, **part)
    print("model           sounds that are not words", flush=True)
    sounds.fetch()
    denoise.code_dir(voices.CODE_REPO, voices.CODE_REVISION, voices.CODE_DIR)
    if full:
        denoise.code_dir()
    for what, repo in FULL if full else []:
        print(f"model           {what} ({repo})", flush=True)
        snapshot_download(repo)
    if engine and neural.THERE:
        print("model           feelings, prepared for this Mac's Neural Engine", flush=True)
        try:
            feelings.prepare()
        except RuntimeError as why:
            print(f"                left out, the graphics chip does it: {why}")
    print("\nReady. From now on nothing leaves this computer. Try: mixscribe your-recording.m4a")
    return 0


if __name__ == "__main__":
    sys.exit(main("--full" in sys.argv, "--neural" in sys.argv))
