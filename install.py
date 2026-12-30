"""Sets mixscribe up on macOS, Linux or Windows:  uv run --no-project install.py
Puts it into .venv here, with the MLX build that fits this computer, and the command mixscribe where uv keeps commands."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WINDOWS = os.name == "nt"


def build() -> list[str]:
    """macOS needs nothing extra. On Linux an NVIDIA card with a driver that is new enough (550), else the processor; on Windows the
    processor, because NVIDIA publishes two of the libraries MLX needs for Linux only."""
    if sys.platform == "darwin":
        return []
    if WINDOWS or os.environ.get("MIXSCRIBE_DEVICE") == "cpu":
        return ["--extra", "cpu"]
    asked = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout if shutil.which("nvidia-smi") else ""
    return ["--extra", "cuda" if asked[:3].isdigit() and int(asked[:3]) >= 550 else "cpu"]


extra = build()
print(f"installing for {extra[-1] if extra else 'Apple graphics'} ...", flush=True)
subprocess.run(["uv", "sync", "--frozen", "--project", str(HERE), *extra], check=True)
commands = Path(subprocess.run(["uv", "tool", "dir", "--bin"], capture_output=True, text=True, check=True).stdout.strip())
commands.mkdir(parents=True, exist_ok=True)
made = HERE / ".venv" / ("Scripts/mixscribe.exe" if WINDOWS else "bin/mixscribe")
link = commands / made.name
if link.exists() and b"mixscribe.cli" not in link.read_bytes():
    sys.exit(f"{link} belongs to something else and stays as it is. mixscribe itself is ready: {made}")
link.unlink(missing_ok=True)
if WINDOWS:
    shutil.copy(made, link)  # it knows where its Python is
else:
    link.symlink_to(made)
if not shutil.which("mixscribe"):
    subprocess.run(["uv", "tool", "update-shell"])
print(f"\nThe command is {link}\nNow run: mixscribe setup   (in a new terminal, if this one does not know the command yet)")
