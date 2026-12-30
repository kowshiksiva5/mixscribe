"""SraVaani 1.5 (ARTPARK-IISc): Indic scripts with English in Latin letters, and the time of every word. Its published code runs on
PyTorch, a window at a time; here its listening half is the MLX network it shares with Bodhan's design (bodhan_mlx.Listener), and its
writing half, one small LSTM and one matrix, takes all windows side by side in numpy. The same words (eval-scripts/ears_check.py)."""
import concurrent.futures
import importlib.util
import json
from pathlib import Path

import numpy as np

from .audio import SR, quiet_cuts
from .child import Helper
from .text import script_runs

MODEL = "ARTPARK-IISc/SraVaani-1.5"
REVISION = "5b421b22c0476987a216619b3705981d294826ad"  # its list of scripts is Python code: pinned to the revision read on 18 Dec 2026
# Penalty on its "say nothing" choice: on fast conversation it drops words (DiarBench tuning, first 5 min of telugu_057,
# hindi_047, hindi_076: pooled strict CER 53.7 at 0, 49.9 at 1, 47.9 at 2, 47.4 at 3; words kept 52% -> 64% at 2).
BLANK_PENALTY = 2.0
WINDOW = 15.0  # longer windows that hold both Hindi and Telugu came out in the wrong script (screening log #1)
STEP = 8 * 160 / SR  # seconds of sound in one step of its listening half
MOST = 10  # tokens it may write at one step
TOGETHER = 64  # windows written side by side
BLOCKED = -1e4


class Sravaani:
    def __init__(self):
        import mlx.core as mx
        import sentencepiece
        from huggingface_hub import snapshot_download

        from . import weights
        from .bodhan_mlx import Listener
        mx.set_cache_limit(1 << 28)
        folder = Path(snapshot_download(MODEL, revision=REVISION))
        spec = importlib.util.spec_from_file_location("sravaani_scripts", folder / "language_restriction.py")
        self.scripts = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.scripts)
        self.pieces = sentencepiece.SentencePieceProcessor(model_file=str(folder / "tokenizer.model"))
        sound = weights.read(folder / "preproc.pt")
        self.bank, self.window = sound["fb"][0], sound["window"]
        all_of_it = weights.flat(weights.read(folder / "model-asr.fp16.ts"))
        self.ears = Listener(17, 8)
        self.ears.put_all({f"model.{name}": mx.array(value) for name, value in all_of_it.items()
                           if name.startswith("encoder.") and not name.endswith(("num_batches_tracked", "pos_enc.pe"))})
        self.w = {name.removeprefix("decoder_joint.").removeprefix("decoder.prediction.").removeprefix("dec_rnn.lstm."): value.astype(np.float32)
                  for name, value in all_of_it.items() if name.startswith("decoder_joint.")}
        self.enc = [mx.array(self.w[f"joint.enc.{part}"]) for part in ("weight", "bias")]
        self.blank = len(self.w["embed.weight"]) - 1

    def listen(self, audio: np.ndarray, cuts: list[tuple[int, int]]) -> list[np.ndarray]:
        """What the network hears in each window: (step, 640), ready for the writing half. Needs no language."""
        import mlx.core as mx

        from .bodhan_mlx import FFT, HOP, log_mel
        from .bodhan_mlx import TOGETHER as AT_ONCE

        def seen(cut):
            clip = audio[cut[0]:cut[1]]
            line = np.pad(np.concatenate([clip[:1], clip[1:] - np.float32(0.97) * clip[:-1]]), FFT // 2)
            return log_mel(line, len(clip) // HOP, self.bank, self.window)
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            frames = list(pool.map(seen, cuts))
        order, heard = sorted(range(len(cuts)), key=lambda n: len(frames[n])), {}
        for i in range(0, len(order), AT_ONCE):  # windows of like length side by side
            group = [n for n in order[i:i + AT_ONCE] if len(frames[n]) > 1]
            if not group:
                continue
            x = np.zeros((len(group), max(len(frames[n]) for n in group) + 1, 128), np.float32)
            for row, n in zip(x, group):
                row[:len(frames[n])] = frames[n]
            states, own = self.ears.heard_in(x, np.array([len(frames[n]) for n in group]), scale=32.0, hide=True)
            states = states.astype(mx.float32) @ self.enc[0].T + self.enc[1]
            for state, count, n in zip(np.array(states), np.array(own).sum(1), group):
                heard[n] = state[:count]
        return [heard.get(n, np.zeros((0, 640), np.float32)) for n in range(len(cuts))]

    def _said(self, heard: list[np.ndarray], allowed: np.ndarray, extra: np.ndarray, which: list) -> list[tuple[list[int], list[int]]]:
        """The likeliest token at every step, as its own code picks it, for windows side by side: (tokens, the steps they were written at).
        `allowed`: the tokens it may write; `extra` (choice, token): what is added to their scores; `which`: a window's choice at each step."""
        w, many = self.w, len(heard)
        ends = np.array([len(x) for x in heard])
        sound = np.zeros((many, max(ends.max(), 1), 640), np.float32)
        chosen = np.zeros(sound.shape[:2], int)
        for n, x in enumerate(heard):
            sound[n, :len(x)], chosen[n, :len(x)] = x, which[n]
        out, plus = w["joint.joint_net.2.weight"], w["joint.joint_net.2.bias"]
        rows = np.r_[allowed, self.blank]
        out, plus, longer, longer_plus = out[rows].T, plus[rows], out[self.blank + 1:].T, plus[self.blank + 1:]
        extra = np.concatenate([extra, np.full((len(extra), 1), -BLANK_PENALTY, np.float32)], 1)
        hidden, cell = np.zeros((many, 640), np.float32), np.zeros((many, 640), np.float32)
        told = np.zeros((many, 640), np.float32)
        logistic = lambda x: 1 / (1 + np.exp(-x))

        def remember(who, tokens):  # the LSTM takes in what was written last
            gates = w["embed.weight"][tokens] @ w["weight_ih_l0"].T + w["bias_ih_l0"] + hidden[who] @ w["weight_hh_l0"].T + w["bias_hh_l0"]
            into, keep, new, show = np.split(gates, 4, 1)
            cell[who] = logistic(keep) * cell[who] + logistic(into) * np.tanh(new)
            hidden[who] = logistic(show) * np.tanh(cell[who])
            told[who] = hidden[who] @ w["joint.pred.weight"].T + w["joint.pred.bias"]

        remember(np.arange(many), np.full(many, self.blank))
        at, tries, said = np.zeros(many, int), np.zeros(many, int), [([], []) for _ in range(many)]
        while len(open_ones := np.flatnonzero(at < ends)):
            now = at[open_ones]
            x = np.maximum(sound[open_ones, now] + told[open_ones], 0)
            token = (x @ out + plus + extra[chosen[open_ones, now]]).argmax(1)
            skip = (x @ longer + longer_plus).argmax(1)  # how many steps it goes on: 0 to 4
            wrote = token < len(allowed)
            for n, k, step in zip(open_ones[wrote], rows[token[wrote]], now[wrote]):
                said[n][0].append(int(k))
                said[n][1].append(int(step))
            if wrote.any():
                remember(open_ones[wrote], rows[token[wrote]])
            tries[open_ones] += 1
            full = tries[open_ones] == MOST
            at[open_ones] += skip + full
            tries[open_ones[(skip > 0) | full]] = 0
        return said

    def _words(self, tokens: list[int], steps: list[int], end: int) -> list[dict]:
        """A word begins with a piece that begins with a space and ends where the next one begins."""
        words = []
        for token, step in zip(tokens, steps):
            if self.pieces.id_to_piece(token).startswith("▁") or not words:
                words.append((step, [token]))
            else:
                words[-1][1].append(token)
        return [{"text": self.pieces.decode(ids), "start": round(a * STEP, 3), "end": round(b * STEP, 3)}
                for (a, ids), b in zip(words, [step for step, _ in words[1:]] + [end])]

    def write(self, heard: list[np.ndarray], cuts: list[tuple[int, int]], languages: dict[str, str], lock: bool = True) -> list[dict]:
        """The timed words of the windows. `languages`: name -> script code of the Indic languages allowed. With several it may write one in the other's
        letters, so each window is written once with all of them and again with each language run (text.script_runs of the first) in its own script."""
        pieces, names = [self.pieces.id_to_piece(n) for n in range(self.pieces.get_piece_size())], list(languages)
        may = np.array([self.scripts.allowed_pieces(pieces, self.scripts.resolve_scripts(some)) for some in (names, *([name] for name in names))])
        allowed = np.flatnonzero(may[0])
        extra = np.where(may[:, allowed], 0, BLOCKED).astype(np.float32)
        row_of = {code: 1 + names.index(name) for name, code in languages.items()}
        words = {}
        order = sorted((n for n in range(len(cuts)) if len(heard[n])), key=lambda n: len(heard[n]))
        for i in range(0, len(order), TOGETHER):
            group = order[i:i + TOGETHER]
            ends = {n: -(-((cuts[n][1] - cuts[n][0]) // 160) // 8) for n in group}
            for n, said in zip(group, self._said([heard[n] for n in group], allowed, extra, [0] * len(group))):
                words[n] = self._words(*said, ends[n])
            again = {}
            for n in group if lock and len(languages) > 1 else []:
                runs = [(int(at / STEP), row_of[code]) for at, code in script_runs(words[n]) if code in row_of]
                if runs:
                    row = np.full(len(heard[n]), runs[0][1])
                    for at, which in runs[1:]:
                        row[at:] = which
                    again[n] = row
            if again:
                for n, said in zip(again, self._said([heard[n] for n in again], allowed, extra, list(again.values()))):
                    words[n] = self._words(*said, ends[n])
        return [{"text": w["text"].strip(), "start": round(a / SR + w["start"], 2), "end": round(a / SR + w["end"], 2)}
                for n, (a, _) in enumerate(cuts) for w in words.get(n, []) if w["text"].strip()]


def words(audio: np.ndarray, languages: dict[str, str], window: float = WINDOW, lock: bool = True, cuts: list[tuple[int, int]] = ()) -> list[dict]:
    """SraVaani's timed words for the whole recording, in windows of at most `window` seconds cut at pauses, or in `cuts` (first sample, one past the last)."""
    cuts, engine = cuts or quiet_cuts(audio, window, window / 2), Sravaani()
    return engine.write(engine.listen(audio, cuts), cuts, languages, lock)


def native_opinion(wav: Path, languages: dict[str, str], windows: list[tuple[float, float]] = (), helper: Helper | None = None) -> list[dict]:
    """words() for `wav` from a process of its own (`helper`, when it was started early). `languages`: name -> script code of the
    Indic languages that may be spoken; `windows`: the seconds to read, else all of it."""
    return (helper or Helper("sravaani")).tell([str(wav), languages, windows]).answer()


if __name__ == "__main__":  # python -m mixscribe.sravaani, then its order: [wav, {language: script}, [[start, end], ...]]
    from .audio import load
    from .child import order, stop_with_parent
    stop_with_parent()
    engine = Sravaani()
    wav, languages, spans = order()
    audio = load(Path(wav))
    cuts = [(int(a * SR), int(b * SR)) for a, b in spans] or quiet_cuts(audio, WINDOW, WINDOW / 2)
    print(json.dumps(engine.write(engine.listen(audio, cuts), cuts, languages), ensure_ascii=False))
