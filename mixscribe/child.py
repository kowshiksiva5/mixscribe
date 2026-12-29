"""Engines run in processes of their own, so their memory is free again afterwards: how one is started, asked and ended. One that
is needed soon is started early: it loads its model while the engine before it is still at work, and waits for its order."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path


class Helper:
    """python -m mixscribe.<module> <args>, which reads its orders, a line of JSON each (order()), and prints one JSON answer last."""

    def __init__(self, module: str, *args: str):
        self.errors = tempfile.TemporaryFile("w+", errors="replace")  # not a pipe: a full one would stop the engine
        env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent)}
        self.process = subprocess.Popen([sys.executable, "-m", f"mixscribe.{module}", *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self.errors, text=True, env=env)

    def tell(self, order) -> "Helper":
        try:
            self.process.stdin.write(json.dumps(order) + "\n")
            self.process.stdin.flush()
        except BrokenPipeError:
            pass  # it has stopped: answer() says why
        return self

    def answer(self):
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


def stop_with_parent(every: float = 2.0) -> None:
    """Ends this process once its parent has exited (the parent id changes when the system adopts the orphan)."""
    parent = os.getppid()
    if parent == 1:  # the run was gone before this engine got here: it would never see the id change
        sys.exit("the run that started this engine has ended")

    def watch():
        while os.getppid() == parent:
            time.sleep(every)
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()
