"""ears_check.py: SraVaani as the app runs it against its own torch code, the real weights, on the CPU. The listening half (bodhan_mlx.Listener) in full
precision on two made-up sounds of different length side by side; the writing half (sravaani._said, numpy) on four windows of the public test file, token
for token and step for step, each held to both languages, then to one. Needs about 6 GB for half a minute."""
import os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); os.environ["HF_HUB_OFFLINE"] = "1"
import mlx.core as mx, torch
from huggingface_hub import snapshot_download
from transformers import AutoModel
from mixscribe import audio, sravaani
from mixscribe.bodhan_mlx import Listener
mx.set_default_device(mx.cpu)
model = AutoModel.from_pretrained(snapshot_download(sravaani.MODEL, revision=sravaani.REVISION), trust_remote_code=True).to("cpu").eval(); model._ensure_loaded()
rng, frames, theirs = np.random.default_rng(2), [], []
for seconds in (3.1, 7.4):
    t = np.arange(int(seconds * 16000)) / 16000
    x = torch.tensor((0.1 * np.sin(2 * np.pi * 180 * t + 5 * np.sin(2 * np.pi * 2.3 * t)) * (0.6 + 0.4 * np.sin(2 * np.pi * 3.1 * t)) + 0.01 * rng.normal(size=len(t))).astype(np.float32))[None]
    with torch.no_grad():
        feats, length = model.extract_features(x, torch.tensor([x.shape[1]])); out = model.forward(input_features=feats, feature_lengths=length.long())
    frames.append((feats[0].T.numpy(), int(length[0]))); theirs.append(out.last_hidden_state[0].T.numpy()[:int(out.encoder_lengths[0])])
ears = Listener(17, 8, mx.float32)
for name, value in [*model.encoder.named_parameters(), *model.encoder.named_buffers()]:
    if not name.endswith(("num_batches_tracked", "pos_enc.pe")): ears._put(f"model.encoder.{name}", mx.array(value.detach().numpy()))
both = np.zeros((2, max(len(f) for f, _ in frames), 128), np.float32)
for row, (f, _) in zip(both, frames): row[:len(f)] = f
states, own = ears.heard_in(both, np.array([n for _, n in frames]), scale=32.0, hide=True)
off = [float(np.abs(mine[:len(want)] - want).max()) if count == len(want) else np.inf for mine, count, want in zip(np.array(states), np.array(own).sum(1), theirs)]
print("off by at most", [f"{x:.1e}" for x in off], "at values up to", [f"{np.abs(x).max():.1f}" for x in theirs])

def theirs_writes(enc, bias):
    """its own greedy writing, a window and a token at a time"""
    cfg = model.config; nd, blank = cfg.num_durations, cfg.blank_id; h = c = torch.zeros(cfg.pred_rnn_layers, 1, cfg.pred_hidden, dtype=model._io_dtype); last, toks, steps, t = blank, [], [], 0
    while t < enc.shape[2]:
        added, need = 0, True
        while need and added < cfg.max_symbols:
            scores, _, h2, c2 = model.decoder_joint(enc.narrow(2, t, 1), torch.tensor([[last]], dtype=torch.int32), torch.ones(1, dtype=torch.int32), h, c); scores = scores[0, 0, 0]
            k, skip = int((scores[:-nd].float() + bias).argmax()), cfg.durations[int(scores[-nd:].argmax())]
            if k != blank: toks.append(k); steps.append(t); h, c, last = h2, c2, k
            added += 1; t += skip; need = skip == 0
        t += added == cfg.max_symbols
    return toks, steps
mine = sravaani.Sravaani(); talk = audio.load(Path(__file__).resolve().parent.parent / "eval-data/long/mixed_clean.wav"); model.decoder_joint, model._io_dtype = model.decoder_joint.float(), torch.float32
build, sp = sys.modules[type(model).__module__].build_logit_bias, model._get_tokenizer(); heard = []
with torch.no_grad():
    for a, b in ((0, 12), (300, 309), (800, 815), (1400, 1406)):
        x = torch.tensor(talk[a * audio.SR:b * audio.SR])[None]; feats, length = model.extract_features(x, torch.tensor([x.shape[1]])); out = model.forward(input_features=feats, feature_lengths=length.long())
        heard.append(out.last_hidden_state[0][:, :int(out.encoder_lengths[0])].float())
    wrote = same = 0; pieces = [mine.pieces.id_to_piece(n) for n in range(mine.pieces.get_piece_size())]
    for names in (("hindi", "telugu"), ("hindi",), ("telugu",)):
        may = mine.scripts.allowed_pieces(pieces, mine.scripts.resolve_scripts(names)); ours = mine._said([x.T.numpy() @ np.array(mine.enc[0]).T + np.array(mine.enc[1]) for x in heard], np.flatnonzero(may), np.zeros((1, int(np.sum(may))), np.float32), [0] * 4)
        bias = torch.tensor(build(sp, list(names), None, sravaani.BLANK_PENALTY)[0], dtype=torch.float32); want = [theirs_writes(x[None], bias) for x in heard]
        wrote += sum(len(t) for t, _ in want); same += sum(x == y for a, b in zip(ours, want) for x, y in zip(zip(*a), zip(*b))) if [len(t) for t, _ in ours] == [len(t) for t, _ in want] else 0
print(f"writing half: {same} of {wrote} tokens the same, at the same steps")
good = max(off) < 5e-3 and same == wrote > 100
print("THE SAME" if good else "DIFFERENT"); sys.exit(not good)
