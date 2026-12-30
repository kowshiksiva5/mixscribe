"""What differs between macOS, Linux and Windows."""
import functools
import os
import shutil
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

WINDOWS, MAC = os.name == "nt", sys.platform == "darwin"


@functools.cache
def ffmpeg() -> str:
    """The system's ffmpeg, else the one that came with the install."""
    if there := shutil.which("ffmpeg"):
        return there
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        raise SystemExit("ffmpeg is not installed: see https://ffmpeg.org/download.html (on a Mac: brew install ffmpeg)") from None


def held(file) -> bool:
    """Takes the open file for this process alone; False while another one has it."""
    try:
        if WINDOWS:
            import msvcrt
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def step_back() -> None:
    """What the person at the computer does goes first."""
    if WINDOWS:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # below normal
    else:
        os.setpriority(os.PRIO_PROCESS, 0, max(10, os.getpriority(os.PRIO_PROCESS, 0)))


def wait_for_end(process: int, every: float = 2.0) -> None:
    """Returns once the process that started this one is gone."""
    if WINDOWS:
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.OpenProcess.restype = ctypes.c_void_p
        if there := kernel.OpenProcess(0x00100000, False, process):
            kernel.WaitForSingleObject(ctypes.c_void_p(there), 0xFFFFFFFF)
        return
    while os.getppid() == process:  # the parent id changes when the system adopts the orphan
        time.sleep(every)


def tell(title: str, text: str) -> None:
    """A notification, where the system has a simple way to show one. Without it the run goes on all the same."""
    if MAC:
        script = 'on run said\ndisplay notification (item 2 of said) with title (item 1 of said)\nend run'
        subprocess.run(["/usr/bin/osascript", "-e", script, title, text], capture_output=True)
    elif there := shutil.which("notify-send"):
        subprocess.run([there, title, text], capture_output=True)


def show(page: Path) -> None:
    webbrowser.open(page.resolve().as_uri())


def in_utf8() -> None:
    """Windows reads and writes files in an old character set unless Python is told otherwise at its start: start again."""
    if WINDOWS and not sys.flags.utf8_mode:
        sys.exit(subprocess.call([sys.executable, "-X", "utf8", "-m", "mixscribe.cli", *sys.argv[1:]], env={**os.environ, "PYTHONUTF8": "1"}))


def may_fetch(what: str) -> None:
    """Only mixscribe setup uses the network."""
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        raise RuntimeError(f"{what} is not on this computer yet: run mixscribe setup")
