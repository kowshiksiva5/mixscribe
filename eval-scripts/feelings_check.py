"""feelings_check.py [seconds]: the MLX copy of the feelings model against transformers' WavLM (the way it ran until 28 Dec 2026), the real weights,
both on the CPU, on made-up sound of a few lengths. Needs about 3 GB for some seconds."""
import json, math, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(R)); os.environ["HF_HUB_OFFLINE"] = "1"
STRETCHES = [[0.0, 1.6], [1.0, 4.3], [4.3, 11.9], [11.0, 11.2]]

def sound():
    rng = np.random.default_rng(1); t = np.arange(12 * 16000) / 16000
    return (0.1 * np.sin(2 * np.pi * 170 * t + 4 * np.sin(2 * np.pi * 2.1 * t)) * (0.6 + 0.4 * np.sin(2 * np.pi * 3.3 * t)) + 0.01 * rng.normal(size=len(t))).astype(np.float32)

def by_torch(out):
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import WavLMConfig, WavLMModel
    from mixscribe import feelings as f
    saved = load_file(hf_hub_download(f.MODEL, "model.safetensors", revision=f.REVISION))
    wavlm = WavLMModel(WavLMConfig(hidden_size=1024, num_hidden_layers=24, num_attention_heads=16, intermediate_size=4096, feat_extract_norm="layer", do_stable_layer_norm=True))
    wavlm.load_state_dict({k.removeprefix("ssl_model.").replace("conv.weight_g", "conv.parametrizations.weight.original0").replace("conv.weight_v", "conv.parametrizations.weight.original1"): v for k, v in saved.items() if k.startswith("ssl_model.")})
    wavlm.eval(); linear = torch.nn.functional.linear; rows = []; audio = sound()
    with torch.inference_mode():
        for a, b in STRETCHES[:3]:
            frames = wavlm(torch.from_numpy((audio[int(a * 16000):int(b * 16000)] - f.MEAN) / (f.STD + 1e-6)).float()[None]).last_hidden_state[0]
            weight = (torch.tanh(linear(frames, saved["pool_model.sap_linear.weight"], saved["pool_model.sap_linear.bias"])) @ saved["pool_model.attention"]).softmax(0)
            mean = (frames * weight).sum(0); spread = ((frames ** 2 * weight).sum(0) - mean ** 2).clamp(min=1e-5).sqrt()
            hidden = linear(torch.cat([mean, spread]), saved["ser_model.fc.0.0.weight"], saved["ser_model.fc.0.0.bias"])
            hidden = torch.nn.functional.layer_norm(hidden, hidden.shape, saved["ser_model.fc.0.1.weight"], saved["ser_model.fc.0.1.bias"]).relu()
            rows.append(linear(hidden, saved["ser_model.out.0.weight"], saved["ser_model.out.0.bias"]).softmax(0).tolist())
    Path(out).write_text(json.dumps(rows))

if len(sys.argv) > 1:
    by_torch(sys.argv[1]); sys.exit()
import bodhan_torch
from mixscribe import feelings
import mlx.core as mx
with tempfile.TemporaryDirectory() as folder:
    out = Path(folder) / "out.json"; subprocess.run([str(bodhan_torch.python()), __file__, str(out)], check=True); want = json.loads(out.read_text())
mx.set_default_device(mx.cpu); got = feelings.likelihoods(lambda wait: (sound(), STRETCHES, True), half=False)
off = max(abs(got[n]["likely"][name] - share) for n, row in enumerate(want) for name, share in zip(feelings.NAMES, row))
for n, row in enumerate(want): print([round(x, 3) for x in row], list(got[n]["likely"].values()))
assert got[3]["likely"]["neutral"] == 1.0
print("ALL THE SAME" if off < 0.0016 else "DIFFERENT", f"(shares off by at most {off:.4f})"); sys.exit(off >= 0.0016)
