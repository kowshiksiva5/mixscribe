"""Engines run in processes of their own, so their memory is free again afterwards: how one is started, asked and ended. One that
is needed soon is started early: it loads its model while the engine before it is still at work, and waits for its order."""
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path

from . import system


class Helper:
    """python -m mixscribe.<module> <args>, which reads its orders, a line of JSON each (order()), and prints one JSON answer last."""

    def __init__(self, module: str, *args: str):
        self.errors = tempfile.TemporaryFile("w+", errors="replace")  # not a pipe: a full one would stop the engine
        env = {**os.environ, "MIXSCRIBE_PARENT": str(os.getpid()), "PYTHONPATH": str(Path(__file__).resolve().parent.parent)}
        self.process = subprocess.Popen([sys.executable, "-m", f"mixscribe.{module}", *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self.errors, text=True, env=env)

    def tell(self, order) -> "Helper":
        try:
            self.process.stdin.write(json.dumps(order) + "\n")
            self.process.stdin.flush()
        except OSError:  # a broken pipe; Windows calls it an invalid argument
            pass  # it has stopped: answer() says why
        return self

    def answer(self, part: Callable | None = None):
        """Its last line. `part` is given each line of JSON before that one, as it comes."""
        if part:
            try:
                self.process.stdin.close()
            except OSError:
                pass  # as in tell()
            said = ""
            for line in self.process.stdout:
                try:
                    before = json.loads(said)
                except ValueError:  # nothing yet, or a line of some library's
                    before = None
                if before is not None:
                    part(before)
                said = line
            self.process.wait()
            self.process.stdout.close()
        else:
            said, _ = self.process.communicate()
        self.errors.seek(0)
        why = self.errors.read().strip()[-600:]
        self.errors.close()
        if self.process.returncode or not said.strip():
            raise RuntimeError(f"it stopped (exit {self.process.returncode}): {why}")
        return json.loads(said.splitlines()[-1])

    def dismiss(self) -> None:
        """It is not needed after all."""
        self.process.kill()
        self.process.communicate()


def order():
    """In a Helper's process: its next order. Without one the run is over, and so is this engine."""
    return json.loads(sys.stdin.readline() or sys.exit("no order came"))


def orders() -> queue.Queue:
    """In a Helper's process that is told more while it works: its orders as they come, None after the last."""
    come = queue.Queue()

    def listen():
        for line in sys.stdin:
            come.put(json.loads(line))
        come.put(None)

    threading.Thread(target=listen, daemon=True).start()
    return come


def stop_with_parent(every: float = 2.0) -> None:
    """Ends this process once the run that started it has ended."""
    parent = int(os.environ.pop("MIXSCRIBE_PARENT", os.getppid()))  # by its number: in a container a run can be process 1
    if not system.WINDOWS and os.getppid() != parent:  # gone before this engine got here
        sys.exit("the run that started this engine has ended")

    def watch():
        system.wait_for_end(parent, every)
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()
