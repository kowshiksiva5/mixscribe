"""bodhan_mlx_check.py: the MLX copy of Bodhan's model against the released torch code, on a tiny model with random weights.
CPU only, some seconds, no big model is loaded. Encoder states, language shares and texts (one and five beams, with and
without the repeat rule, clips of very different lengths together, trained weights added) must be the same."""
import json, logging, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(R)); os.environ["HF_HUB_OFFLINE"] = "1"; logging.disable(logging.WARNING)
MOST = 70; LANG = ("te", "hi"); TRIES = [(1, 0), (5, 0), (5, 3), (3, 2)]  # beams, repeats

def clips():
    rng = np.random.default_rng(5); out = []
    for seconds in (0.4, 1.7, 3.1, 9.3, 2.2, 6.0):
        t = np.arange(int(seconds * 16000)) / 16000
        out.append((0.2 * np.sin(2 * np.pi * rng.uniform(100, 900) * t * (1 + 0.3 * np.sin(3 * t))) + 0.02 * rng.normal(size=len(t))).astype(np.float32))
    return out

def by_torch(folder: Path):
    import torch
    from types import SimpleNamespace
    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file
    from bodhan_torch import bodhan
    code = Path(snapshot_download(bodhan.BODHAN, revision=bodhan.BODHAN_REVISION, ignore_patterns=["nemo/*"])); sys.path.insert(0, str(code))
    from configuration_indic_canary import IndicCanaryConfig
    from feature_extraction_indic_canary import IndicCanaryFeatureExtractor
    from modeling_indic_canary import IndicCanaryForConditionalGeneration
    from tokenization_indic_canary import IndicCanaryTokenizer
    config = IndicCanaryConfig(d_model=64, encoder_layers=3, encoder_ffn_dim=128, subsampling_conv_channels=16, decoder_layers=2, decoder_ffn_dim=128)
    torch.manual_seed(3); model = IndicCanaryForConditionalGeneration(config).eval()
    with torch.no_grad():
        for name, value in model.named_parameters():
            if value.ndim > 1: value.normal_(0, 0.35 if "token_embedding" in name else 0.12)
        model.model.decoder.embedding.position_embedding.pos_enc.normal_(0, 0.3)
        for layer in model.model.encoder.layers: layer.conv.batch_norm.running_mean.normal_(0, 0.1); layer.conv.batch_norm.running_var.uniform_(0.5, 2)
        model.lm_head.bias.normal_(0, 0.3); model.lm_head.bias[3] = 7.5; model.lm_head.bias[2] = 5.5
        for layer in model.model.decoder.layers: layer.second_sub_layer.out_projection.weight.mul_(6)  # the sound must matter, or all clips get one text
    save_file({k: v.contiguous().clone() for k, v in model.state_dict().items() if k != "lm_head.weight"}, folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps(config.to_dict()))
    for name in ("feature_extractor.safetensors", "tokenizer_spl_tokens.model", "tokenizer_multilingual.model"): (folder / name).symlink_to(code / name)
    names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "layers" in n and "linear_pos" not in n][::3]
    torch.save({f"{n}.{part}": torch.randn(*shape) * 0.05 for n in names for w in (model.get_submodule(n).weight,) for part, shape in (("down", (4, w.shape[1])), ("up", (w.shape[0], 4)))} | {"for": "te", "strength": 1.5}, folder / "te.pt")
    asr = SimpleNamespace(model=model, fe=IndicCanaryFeatureExtractor.from_pretrained(str(code)), tokenizer=IndicCanaryTokenizer.from_pretrained(str(code)), device="cpu")
    model.generation_config.eos_token_id = [3, 2]  # as in the released generation_config.json
    generate = model.generate; model.generate = lambda **more: generate(**{**more, "max_new_tokens": MOST})
    out = {}
    for trained in (False, True):
        if trained: bodhan.tune(model, folder / "te.pt")
        states, _ = bodhan.encoded(asr, clips()); np.save(folder / f"states{int(trained)}.npy", states.last_hidden_state.detach().numpy())
        out[str(trained)] = {"heard": bodhan.heard(asr, clips(), list(LANG)), "texts": {f"{b},{r}": bodhan.written(asr, clips(), code, r, b) for (b, r), code in zip(TRIES, LANG * 2)}}
    (folder / "out.json").write_text(json.dumps(out)); (folder / "code").write_text(str(code))

if len(sys.argv) > 1:
    by_torch(Path(sys.argv[1])); sys.exit()
from mixscribe import bodhan
with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    import bodhan_torch
    subprocess.run([str(bodhan_torch.python()), __file__, str(folder)], check=True)
    import mlx.core as mx
    import torch
    mx.set_default_device(mx.cpu)
    from mixscribe import bodhan_mlx
    from mixscribe.bodhan_mlx import Reader; bodhan_mlx.MOST = MOST
    reader = Reader(folder, Path((folder / "code").read_text()), mx.float32); want = json.loads((folder / "out.json").read_text()); wrong = 0
    for trained in (False, True):
        if trained:
            parts = torch.load(folder / "te.pt", weights_only=True)
            reader.tune({k[:-5]: (parts[k].numpy(), parts[k[:-5] + ".up"].numpy()) for k in parts if k.endswith(".down")}, parts["strength"])
        states, own = reader.encoded(clips()); theirs = np.load(folder / f"states{int(trained)}.npy"); off = np.abs(np.array(states) - theirs)[np.array(own)].max()
        heard = reader.heard(clips(), list(LANG)); same = all(a[0] == b[0] and abs(a[1] - b[1]) < 1e-4 for a, b in zip(heard, want[str(trained)]["heard"])); wrong += off > 2e-3 or not same
        print(f"trained {trained}: encoder off by at most {off:.1e} (values up to {np.abs(theirs).max():.1f}), languages the same: {same}")
        for (b, r), code in zip(TRIES, LANG * 2):
            texts, ref = reader.written(clips(), code, r, b), want[str(trained)]["texts"][f"{b},{r}"]
            wrong += texts != ref; print(f"  beams {b} repeats {r}: {sum(x == y for x, y in zip(texts, ref))} of {len(ref)} texts the same; lengths {[len(x) for x in ref]}")
print("ALL THE SAME" if not wrong else f"{wrong} DIFFERENT"); sys.exit(bool(wrong))
