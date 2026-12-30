"""Speech engines. Lead: NVIDIA Nemotron-3.5-Transcribe (MLX, official NVFP4 weights). Witness: a Whisper, tuned for Hindi
where it fits. SraVaani, the other witness, is in sravaani.py."""
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import small
from .audio import SR, quiet_cuts
from .child import Helper
from .text import collapse_loops, loop_share

NEMOTRON = "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4"
WHISPER = "mlx-community/whisper-large-v3-mlx"
HINGLISH = "Oriserve/Whisper-Hindi2Hinglish-Apex"
# Scripts SraVaani writes (others only vote): Telugu, where it beat the Nemotron run on the tuning file by far (skeleton
# Telugu-English WER 29.1 vs 53.1 clean, 32.4 vs 63.3 noisy); Hindi stays with Nemotron (15.7 / 26.3 vs 16.1 / 20.0).
SRAVAANI_WRITES = ("te",)
DRAFTS = 4  # words Nemotron's small draft head guesses ahead; the big model checks each, so the text stays its own
NOT_SPEECH = {"", "nan"}  # the Hindi-tuned model writes the literal word "nan" where it hears only noise
SCRIPTS = {"hindi": "Devanagari", "marathi": "Devanagari", "telugu": "Telugu script", "tamil": "Tamil script",
           "kannada": "Kannada script", "malayalam": "Malayalam script", "bengali": "Bengali script",
           "gujarati": "Gujarati script", "punjabi": "Gurmukhi", "odia": "Odia script", "urdu": "Urdu script"}
# Prompts are the model card's own: "Code-switching / script control", "Verbatim ASR" and "Speech translation".
VERBATIM = ("Audio transcription. Language: as spoken. Wording: verbatim, including fillers and repetitions. "
            "Formatting: punctuation and capitalization. Output: transcript only.")
TRANSLATE = "Please translate the given speech to English."
TOKENS_PER_SECOND = 12  # generous: clean Hinglish runs near 5; a decode that needs more is looping
# A second engine left to MLX's defaults grew to 32 GB on a 30-minute file beside the main engine (telugu_048, 21 Dec
# 2026): MLX keeps freed buffers up to its whole memory limit. Capped at 2 GB, 10 minutes of it peaked at 6.3 GB
# instead of 19.1 with the same words. Its retries at higher temperatures sample at random, so two runs differed
# on half their words; a fixed seed makes each run repeat the last.
WITNESS_CACHE_BYTES = 2_000_000_000
MAIN_CACHE_BYTES = 1_000_000_000  # the same for the main engine: its loading alone left 15 GB of freed buffers behind
WITNESS_SEED = 0


def prompt_for(languages: list[str], terms: list[str] | None = None) -> str:
    indic = [f"{lang.title()} in {SCRIPTS[lang]}" for lang in languages if lang in SCRIPTS]
    if indic:
        prompt = ("Transcribe verbatim in the original languages. Preserve hesitations and false starts. "
                  f"Write {', '.join(indic)} and English in Latin script. Return only the transcript.")
    else:
        prompt = VERBATIM
    if terms:
        prompt += f" Context terms: {', '.join(terms)}."
    return prompt


def looping_tail(ids: list[int]) -> int:
    """Tokens to drop when the tail is one unit repeated 3+ times over 30+ tokens (a decode stuck in a loop), else 0."""
    for unit in range(1, 41):
        reps = 1
        while len(ids) >= unit * (reps + 1) and ids[-unit * (reps + 1):len(ids) - unit * reps] == ids[-unit:]:
            reps += 1
        if reps >= 3 and unit * reps >= 30:
            return unit * (reps - 1)
    return 0


def reread_tail(ids: list[int], size: int = 30) -> int:
    """Tokens to drop when the last `size` tokens already stand earlier in the answer: the model has gone back and is
    writing a passage out again (seen with units of 150+ tokens, which looping_tail does not reach), else 0."""
    if len(ids) < 2 * size:
        return 0
    tail = ids[-size:]
    for at in range(len(ids) - 2 * size, -1, -1):
        if ids[at] == tail[0] and ids[at:at + size] == tail:
            extra = 0  # the copy began before the tail: walk both back while they still match
            while at - extra > 0 and ids[at - extra - 1] == ids[len(ids) - size - extra - 1] and len(ids) - size - extra - 1 > at + size:
                extra += 1
            return size + extra
    return 0


class Nemotron:
    def __init__(self, model_id: str = NEMOTRON):
        if not small.there(model_id):
            sys.exit("That needs the 30B model, which is not on this computer. To fetch it (27 GB), run: mixscribe setup --full")
        import mlx.core as mx
        from mlx_audio.stt import load
        mx.set_cache_limit(MAIN_CACHE_BYTES)
        self.model = load(model_id, strict=True)
        mx.clear_cache()

    def transcribe(self, clip: np.ndarray, prompt: str, offset: float = 0.0, timestamps: bool = True,
                   lead_text: str = "", lead_seconds: float = 0.0) -> dict:
        """One window. Returns text, timed words (file time) and how the decode stopped: 'end', 'loop' or 'length'.

        `lead_text` is the already-known transcript of the clip's first `lead_seconds`. The answer is forced to start
        with it, so the model carries on as a verbatim transcript in the same scripts. Without it a noisy window often
        comes back as a one-line English gist.
        """
        import mlx.core as mx
        budget = int((len(clip) / SR - lead_seconds) * TOKENS_PER_SECOND) + 100
        try:
            text, segments, stopped = self._decode(clip, prompt, lead_text, budget, timestamps)
        except ValueError:  # the aligner refuses a transcript that cannot fit the audio: a failed decode
            return {"text": "", "words": [], "stopped": "length"}
        finally:
            mx.clear_cache()
        words = [{"text": w["text"], "start": round(w["start"] + offset, 2), "end": round(w["end"] + offset, 2)}
                 for w in segments or [] if w["text"].strip()]
        if loop_share(text) > 0.15:
            stopped = "loop"
        return {"text": collapse_loops(text), "words": words, "stopped": stopped}

    def _decode(self, clip, prompt, lead_text, budget, timestamps):
        """mlx-audio's own generate() with two additions: the answer starts with `lead_text`, and a loop ends the decode."""
        import mlx.core as mx
        from mlx_audio.stt.models.nemotron_transcribe.nemotron_transcribe import resolve_prompt
        from mlx_audio.stt.models.nemotron_transcribe.speculative import speculative_generate_step
        from mlx_audio.stt.models.nemotron_transcribe.timestamps import align_words
        from mlx_audio.stt.utils import wired_limit
        m = self.model
        with wired_limit(m):
            prepared = m._prepare_inputs(clip, resolve_prompt("asr", prompt, None, None, m.config.audio_locator_tag),
                                         None, False, timestamps)
            tokens, embeddings = prepared[:2]
            lead = m._tokenizer.encode(lead_text, add_special_tokens=False) if lead_text else []
            if lead:
                ids = mx.array(lead)
                tokens = mx.concatenate([tokens, ids])
                embeddings = mx.concatenate([embeddings, m.llm.backbone.embeddings(ids[None])[0].astype(embeddings.dtype)])
            made, stopped = [], "length"
            for token, _ in speculative_generate_step(tokens, m, input_embeddings=embeddings, max_tokens=budget, num_draft_tokens=DRAFTS):
                if token in m.config.eos_token_id:
                    stopped = "end"
                    break
                made.append(int(token))
                if len(made) % 10 == 0 and (drop := looping_tail(made) or reread_tail(made)):
                    made, stopped = made[:-drop], "loop"
                    break
            text = m._tokenizer.decode(lead + made)
            segments = None
            if timestamps:
                states, probabilities, duration = prepared[2]
                # The answer names no speakers, so mlx-audio would fit all of it into the talk of the one speaker it
                # matches best: words landed up to a minute off (58 of 141 inside their clip; 134 of 142 with everyone's
                # talk) and with five speakers it refused good transcripts whole.
                anyone = np.array(probabilities[0].astype(mx.float32)).max(axis=1, keepdims=True)
                segments = align_words(text, m._alignment_tokenizer, m.ctc_timestamp, states, anyone, duration, m.config.pe_encoder_config,
                                       special_tokens=m._tokenizer.all_special_tokens,
                                       speaker_frame_seconds=m.config.processor_config.hop_length / m.sample_rate)
        return text, segments, stopped


class Whisper:
    """A second model family: its mistakes are not Nemotron's. Used to confirm words, never as the main text.

    HINGLISH is whisper-large-v3-turbo tuned on about 700 hours of noisy Indian Hindi. It writes Hindi in Latin script
    under the English token (asked for 'hi' it collapses), so always give it language 'en'. On the test call it agreed
    with Nemotron on 61% of words; plain Whisper large-v3 on 32%."""

    def __init__(self, model_id: str = WHISPER):
        self.model_id, self.model = model_id, None
        if model_id == HINGLISH:  # published in transformers format, which mlx-audio reads as it is
            from mlx_audio.stt import load
            self.model = load(model_id)

    def transcribe(self, clip: np.ndarray, language: str | None, offset: float = 0.0, quick: bool = False) -> dict:
        """`quick`: one attempt per half minute, no retries at higher temperatures. Enough to see whether the engine
        fits a sample, and several times faster on speech in a language it was not asked for."""
        options = dict(language=language, word_timestamps=True, condition_on_previous_text=False,
                       hallucination_silence_threshold=2.0, verbose=None, **({"temperature": 0.0} if quick else {}))
        if self.model is not None:
            segments = self.model.generate(clip, **options).segments
        else:
            import mlx_whisper
            segments = mlx_whisper.transcribe(clip, path_or_hf_repo=self.model_id, **options)["segments"]
        words = [{"text": w["word"].strip(), "start": round(float(w["start"]) + offset, 2), "end": round(float(w["end"]) + offset, 2)}
                 for s in segments for w in s.get("words", []) if w["word"].strip(" .,?!").lower() not in NOT_SPEECH]
        return {"text": collapse_loops(" ".join(w["text"] for w in words)), "words": words}


def second_opinion(model_id: str, language: str, wav: Path, windows: list[tuple[float, float]], quick: bool = False) -> list[list[dict]]:
    """The timed words a Whisper hears in each window of `wav`, from a process of its own. The Hindi-tuned model
    loads through mlx-audio and plain large-v3 through mlx-whisper, and the two in one process crash it (segfault,
    seen 16 Dec 2026); apart, neither can take the decodes of the main engine down with it."""
    done = subprocess.run([sys.executable, "-m", "mixscribe.engines", model_id, language, str(wav), json.dumps(windows), str(int(quick))],
                          capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"second engine {model_id} stopped (exit {done.returncode}): {done.stderr.strip()[-600:]}")
    return json.loads(done.stdout.splitlines()[-1])


def language_shares(wav: Path, windows: list[tuple[float, float]], helper: Helper | None = None) -> dict[str, float]:
    """How likely plain Whisper finds each language ({'es': 0.97, ...}), averaged over windows of at most 30 s, from a
    process of its own (`helper`, when it was started early)."""
    return (helper or Helper("engines", "languages")).tell([str(wav), windows]).answer()


def _language_shares(asked) -> dict[str, float]:
    """`asked` gives the sound and the windows once the model is there. Its listening half has left memory before its writing half is read."""
    import mlx.core as mx
    from huggingface_hub import snapshot_download
    from mlx.utils import tree_unflatten
    from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
    from mlx_whisper.whisper import ModelDimensions, Whisper

    from .device import HALF
    mx.set_cache_limit(1 << 28)
    folder = Path(snapshot_download(WHISPER))
    config = json.loads((folder / "config.json").read_text())
    model, total = Whisper(ModelDimensions(**{name: value for name, value in config.items() if name != "model_type"}), HALF), {}

    def put(half: str) -> None:
        with np.load(folder / "weights.npz") as held:
            model.update(tree_unflatten([(name, mx.array(held[name]).astype(HALF)) for name in held.files if name.startswith(half)]))
        mx.eval(model[half].parameters())

    put("encoder")
    audio, windows = asked()
    heard = []
    for a, b in windows:
        mel = log_mel_spectrogram(audio[int(a * SR):int(b * SR)], n_mels=model.dims.n_mels, padding=N_SAMPLES)
        heard.append(model.encoder(pad_or_trim(mel, N_FRAMES, axis=-2).astype(HALF)[None]))
        mx.eval(heard)
    del model.encoder
    mx.clear_cache()
    put("decoder")
    for sound in heard:
        for code, share in model.detect_language(sound)[1][0].items():
            total[code] = total.get(code, 0.0) + share / len(windows)
    return {code: round(share, 3) for code, share in sorted(total.items(), key=lambda x: -x[1])[:8]}


if __name__ == "__main__":  # python -m mixscribe.engines <model> <language> <wav> <[[start, end], ...]> <quick: 0 or 1>
    from .audio import load
    from .child import order, stop_with_parent
    stop_with_parent()
    import mlx.core as mx
    mx.set_cache_limit(WITNESS_CACHE_BYTES)
    mx.random.seed(WITNESS_SEED)
    if sys.argv[1] == "languages":  # python -m mixscribe.engines languages, then its order: [wav, [[start, end], ...]]
        def asked():
            wav, windows = order()
            return load(Path(wav)), windows
        print(json.dumps(_language_shares(asked)))
        sys.exit()
    engine, sound = Whisper(sys.argv[1]), load(Path(sys.argv[3]))
    print(json.dumps([engine.transcribe(sound[int(a * SR):int(b * SR)], sys.argv[2], offset=a, quick=sys.argv[5] == "1")["words"]
                      for a, b in json.loads(sys.argv[4])], ensure_ascii=False))
