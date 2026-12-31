"""Offline CPU inference for the V25 Qwen3-8B three-action policy.

Only NumPy and the Python standard library are needed. The caller supplies the
tokenized prompts and the checkpoint's blank-prompt calibration. All 36 decoder
blocks and the trained LoRA projections run locally. This is an inference path,
not a general tokenizer or text generator.

Weights are mapped read-only one tensor at a time. BLAS computes in float32
with BF16 weights expanded in tiles. Hidden states are rounded to BF16 at block
operations. This approximates the CUDA training runtime, but a different matrix
reduction order or attention implementation can affect close decisions.
"""
import json
from pathlib import Path
from time import perf_counter

import numpy as np


class _Weights:
    """Minimal safetensors reader for this exact model and its FP32 adapters."""
    def __init__(self, files, kind):
        self.table = {}
        self.dtype = np.dtype({"BF16": "<u2", "F32": "<f4"}[kind])
        for file in files:
            with file.open("rb") as f:
                n = int.from_bytes(f.read(8), "little")
                if not 1 < n < 16 * 1024**2:
                    raise ValueError(f"Invalid safetensors header: {file.name}")
                header = json.loads(f.read(n))
                length = file.stat().st_size
                for key, meta in header.items():
                    if key == "__metadata__":
                        continue
                    shape = tuple(meta["shape"])
                    a, b = meta["data_offsets"]
                    if (key in self.table or meta["dtype"] != kind or
                            not 0 <= a < b <= length - n - 8 or
                            np.prod(shape) * self.dtype.itemsize != b - a):
                        raise ValueError(f"Invalid or duplicate tensor: {key}")
                    self.table[key] = (file, n + 8 + a, shape)

    def __getitem__(self, name):
        file, offset, shape = self.table[name]
        return np.memmap(file, dtype=self.dtype, mode="r", offset=offset, shape=shape)


def _expand(words):
    """BF16 bit pattern to exact float32 values."""
    return np.left_shift(np.asarray(words), 16, dtype=np.uint32).view(np.float32)


def _bf(x):
    """Round an ephemeral float32 array to BF16, nearest and ties to even."""
    bits = x.view(np.uint32)
    bits += np.uint32(0x7fff) + ((bits >> 16) & np.uint32(1))
    bits &= np.uint32(0xffff0000)
    return x


def _projections(adapter):
    cfg = json.loads((adapter / "adapter_config.json").read_bytes())
    names = {"q_proj", "v_proj", "o_proj", "down_proj"}
    if (cfg["r"] != 8 or cfg["lora_alpha"] != 16 or cfg["use_dora"] or
            cfg["use_rslora"] or cfg["bias"] != "none" or
            set(cfg["target_modules"]) != names or
            cfg["layers_to_transform"] != [32, 33, 34, 35]):
        raise ValueError("Expected V25 rank-8 Qwen3 LoRA")
    state = _Weights([adapter / "adapter_model.safetensors"], "F32")
    out = {}
    for layer in cfg["layers_to_transform"]:
        for name in names:
            module = "mlp" if name == "down_proj" else "self_attn"
            key = f"model.layers.{layer}.{module}.{name}"
            a, b = [state[f"base_model.model.{key}.lora_{side}.weight"].copy()
                    for side in ("A", "B")]
            out[key] = (a, b, np.float32(cfg["lora_alpha"] / cfg["r"]))
    if len(state.table) != 2 * len(out):
        raise ValueError("Unexpected adapter tensors")
    return out


def predict(base: Path, adapter: Path, ids: list[list[int]],
            bias: list[float]) -> list[list[float]]:
    """Return one calibrated score vector [keep, fixed C4, allow C4] per prompt."""
    started = perf_counter()
    base, adapter = Path(base), Path(adapter)
    cfg = json.loads((base / "config.json").read_bytes())
    dimensions = (cfg["model_type"], cfg["num_hidden_layers"], cfg["hidden_size"],
                  cfg["num_attention_heads"], cfg["num_key_value_heads"],
                  cfg["head_dim"], cfg["intermediate_size"])
    if dimensions != ("qwen3", 36, 4096, 32, 8, 128, 12288) or cfg.get("rope_scaling"):
        raise ValueError("Expected the original Qwen3-8B architecture")
    if not ids or any(not 0 < len(row) <= 1536 for row in ids):
        raise ValueError("Expected 1 to 1536 tokens per prompt")
    if len(bias) < 3 or not np.isfinite(bias[:3]).all():
        raise ValueError("Missing Qwen3-8B calibration")
    weights = _Weights([base / f"model-{i:05d}-of-00005.safetensors"
                        for i in range(1, 6)], "BF16")
    lora = _projections(adapter)
    batch = len(ids)
    length = max(map(len, ids))
    tokens = np.zeros((batch, length), dtype=np.int64)
    last = np.array([len(row) - 1 for row in ids])
    for i, row in enumerate(ids):
        tokens[i, :len(row)] = row
    if tokens.min() < 0 or tokens.max() >= cfg["vocab_size"]:
        raise ValueError("Out-of-range token")
    # Causal attention makes the right padding irrelevant at each last token.
    x = _expand(weights["model.embed_tokens.weight"][tokens])
    inv_freq = 1 / np.power(np.float32(cfg["rope_theta"]),
                            np.arange(0, 128, 2, dtype=np.float32) / 128)
    angle = np.arange(length, dtype=np.float32)[:, None] * inv_freq
    angle = np.concatenate((angle, angle), axis=-1)
    cos, sin = _bf(np.cos(angle)), _bf(np.sin(angle))
    future = np.triu(np.ones((length, length), dtype=bool), 1)

    def rms(t, name):
        v = np.mean(t * t, axis=-1, keepdims=True)
        z = _bf(t * (1 / np.sqrt(v + np.float32(cfg["rms_norm_eps"]))))
        return _bf(z * _expand(weights[name + ".weight"]))

    def linear(t, name):
        matrix = weights[name + ".weight"]
        inp = t.reshape(-1, t.shape[-1])
        out = np.empty((len(inp), matrix.shape[0]), dtype=np.float32)
        # Limit the transient full-precision tile to 48 MiB.
        for i in range(0, matrix.shape[0], 1024):
            tile = _expand(matrix[i:i + 1024])
            out[:, i:i + len(tile)] = inp @ tile.T
            del tile
        _bf(out)
        if name in lora:
            a, b, scale = lora[name]
            out += ((inp @ a.T) @ b.T) * scale
            _bf(out)
        return out.reshape(*t.shape[:-1], matrix.shape[0])

    def rotate(t):
        rot = np.concatenate((-t[..., 64:], t[..., :64]), axis=-1)
        return _bf(_bf(t * cos) + _bf(rot * sin))

    def attention(t, key):
        def project(letter, n):
            h = linear(t, key + letter + "_proj").reshape(batch, length, n, 128)
            if letter != "v":
                h = rms(h, key + letter + "_norm")
                return rotate(h.transpose(0, 2, 1, 3))
            return h.transpose(0, 2, 1, 3)

        q = project("q", 32)
        k = project("k", 8)
        v = project("v", 8)
        # Four consecutive query heads share one key/value head. Process in
        # groups to avoid materializing a [batch, 32, length, length] matrix.
        y = np.empty_like(q)
        for j in range(8):
            h = slice(j * 4, (j + 1) * 4)
            scores = q[:, h] @ k[:, j:j + 1].swapaxes(-2, -1)
            scores *= np.float32(128 ** -0.5)
            scores[..., future] = -np.inf
            scores -= scores.max(axis=-1, keepdims=True)
            np.exp(scores, out=scores)
            scores /= scores.sum(axis=-1, keepdims=True)
            y[:, h] = scores @ v[:, j:j + 1]
        z = _bf(y).transpose(0, 2, 1, 3).reshape(batch, length, 4096)
        return linear(z, key + "o_proj")

    def mlp(t, key):
        gate = linear(t, key + "gate_proj")
        with np.errstate(over="ignore"):
            gate = _bf(gate / (1 + np.exp(-gate)))
        gate *= linear(t, key + "up_proj")
        return linear(_bf(gate), key + "down_proj")

    print(f"Qwen3-8B CPU + LoRA | {batch} prompts | {length} tokens", flush=True)
    for i in range(36):
        prefix = f"model.layers.{i}."
        x = _bf(x + attention(rms(x, prefix + "input_layernorm"), prefix + "self_attn."))
        x = _bf(x + mlp(rms(x, prefix + "post_attention_layernorm"), prefix + "mlp."))
        if i == 0 or (i + 1) % 6 == 0:
            print(f"  CPU layers {i + 1}/36 | {perf_counter() - started:.1f} s", flush=True)
    hidden = rms(x[np.arange(batch), last], "model.norm")
    # Qwen3's single-token A, B and C IDs are 32, 33 and 34.
    head = _expand(weights["lm_head.weight"][32:35])
    logits = hidden @ head.T - np.asarray(bias[:3], dtype=np.float32)
    if not np.isfinite(logits).all():
        raise ArithmeticError("Non-finite Qwen logits")
    return logits.tolist()
