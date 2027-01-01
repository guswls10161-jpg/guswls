"""Frozen Qwen trunk, last-four-block LoRA and the five GraphSAGE models.
No executive or text model is trained on unverified conversational claims.
"""

import shutil
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file, load_file
from peft import get_peft_model_state_dict
from ..checkpoint_registry import WEIGHTS, active
from ..chat.qwen_worker import SYSTEM, strategy_prompt, Worker

ORDERS = ("ABC", "BCA", "CAB")
RESTORE = [[order.index(x) for x in "ABC"] for order in ORDERS]


def loss(scores, pairs):
    a, b, sign, weight = zip(*pairs)
    sign = scores.new_tensor(sign)
    weight = scores.new_tensor(weight)
    return (
        F.softplus(-sign * (scores[list(a)] - scores[list(b)])) * weight
    ).sum() / weight.sum()


def clipstep(params, opt):
    norm = float(torch.nn.utils.clip_grad_norm_(params, 0.8, error_if_nonfinite=True))
    if norm <= 0 or any(p.grad is None for p in params):
        raise ValueError("degenerate training gradient")
    opt.step()
    if not all(torch.isfinite(p).all() for p in params):
        raise ArithmeticError("invalid update")
    opt.zero_grad(set_to_none=True)
    return norm


class Language:
    """Cached prefix is recomputed every run. Labels are *never* in its prompt."""

    def __init__(self):
        self.w = Worker(trainable=True)
        self.trainable = [p for p in self.w.model.parameters() if p.requires_grad]
        if sum(p.numel() for p in self.trainable) != 1212416:
            raise ArithmeticError("Unexpected trainable weights")
        self.prefix, self.kwargs = {}, {}
        self.net = self.w.base.model
        torch.set_num_threads(1)
        self.opt = torch.optim.AdamW(
            self.trainable, lr=2e-5, betas=(0.9, 0.95), weight_decay=0.0, foreach=False
        )

    def tail(self, k):
        top, pos = self.prefix[k]
        h = top.cuda()
        for layer in self.net.layers[32:]:
            h = layer(h, **self.kwargs[h.shape[1]])
        return F.linear(self.net.norm(h)[0, pos].float(), self.w.head[:3])

    @torch.no_grad()
    def cache(self, key, summary):
        for i, order in enumerate(ORDERS):
            k = key, i
            text = strategy_prompt(summary, order)
            pos = len(self.w.tokenize(SYSTEM, text)) - 1

            def capture(_, args, kwargs):
                x = args[0]
                self.prefix[k] = (x.detach().cpu(), pos)
                self.kwargs.setdefault(x.shape[1], kwargs)

            hook = self.net.layers[32].register_forward_pre_hook(capture, with_kwargs=True)
            try:
                first = self.w.logits(SYSTEM, text, 3)
            finally:
                hook.remove()
            if first != self.tail(k).tolist():
                raise RuntimeError("mismatch in frozen prefix")

    @torch.no_grad()
    def score(self, key):
        return torch.stack([self.tail((key, i))[r] for i, r in enumerate(RESTORE)]).mean(0)

    def cycle(self, records):
        total = 0.0
        self.opt.zero_grad(set_to_none=True)
        for k, r in records.items():
            # Chain rule through cyclic menu rotations with one decoder trace at a time.
            avg = self.score(k).requires_grad_()
            value = loss(avg, r["pairs"]) / len(records)
            (derivative,) = torch.autograd.grad(value, avg)
            for i, restore in enumerate(RESTORE):
                self.tail((k, i))[restore].backward(derivative / 3.0)
            total += float(value.detach())
        return dict(loss=total, norm=clipstep(self.trainable, self.opt))

    def save(self, dest):
        out = Path(dest) / "adapter"
        out.mkdir()
        shutil.copyfile(
            WEIGHTS / "adapter" / "adapter_config.json", out / "adapter_config.json"
        )
        state = {
            k: v.detach().cpu().contiguous()
            for k, v in get_peft_model_state_dict(self.w.model).items()
        }
        file = out / "adapter_model.safetensors"
        save_file(state, str(file), metadata={"format": "pt"})
        loaded = load_file(str(file))
        original = load_file(str(active()[0] / "adapter/adapter_model.safetensors"))
        if set(original) != set(state) or not all(
            torch.equal(v, loaded[k]) for k, v in state.items()
        ):
            raise ValueError("LoRA format mismatch")
        return sum(int(torch.count_nonzero(original[k] != v)) for k, v in state.items())


class Graph:
    """Equivalent torch graph flow for all seeds. No pickle or torch.load."""

    def __init__(self, records):
        torch.set_num_threads(1)
        with np.load(active()[0] / "gnn.npz", allow_pickle=False) as bank:
            self.p = {
                k: torch.tensor(bank[k], requires_grad=k not in ("mean", "std"))
                for k in bank.files
            }
        self.trainable = [p for p in self.p.values() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.trainable, lr=3e-4, weight_decay=1e-4)
        self.rows = {}
        for k, r in records.items():
            x = (torch.from_numpy(r["x"]) - self.p["mean"]) / self.p["std"]
            g = torch.from_numpy(r["g"]).long()
            self.rows[k] = (
                x.clamp(-5, 5),
                torch.from_numpy(r["e"]).long(),
                g,
                torch.bincount(g).float(),
            )

    def forward(self, key):
        x, e, g, counts = self.rows[key]
        x = x[None].expand(5, -1, -1)

        def dense(h, k):
            return (
                torch.bmm(h, self.p[k + ".weight"].transpose(1, 2))
                + self.p[k + ".bias"][:, None]
            )

        x = F.silu(dense(x, "enc"))
        for i in range(2):
            groups = (
                x.new_zeros((5, len(counts), 24)).index_add_(1, g, x) / counts[None, :, None]
            )
            m = torch.cat((x, x[:, e].mean(2), groups[:, g]), -1)
            x = x + F.silu(dense(m, f"layers.{i}"))
        agg = torch.cat([x.mean(1), x.amax(1)], 1)
        return dense(F.silu(dense(agg[:, None], "out.0")), "out.2")[:, 0]

    @torch.no_grad()
    def score(self, k):
        return self.forward(k)[:, :3].mean(0)

    def cycle(self, records):
        self.opt.zero_grad(set_to_none=True)
        total = 0.0
        for k, r in records.items():
            y = self.forward(k)
            valid = list(r["risk"])
            target = y.new_tensor([r["risk"][i] for i in valid]).expand(5, -1)
            aux = F.binary_cross_entropy_with_logits(y[:, 3:][:, valid], target)
            value = (loss(y[:, :3].mean(0), r["pairs"]) + 0.1 * aux) / len(records)
            value.backward()
            total += float(value.detach())
        return dict(loss=total, norm=clipstep(self.trainable, self.opt))

    def save(self, dest):
        state = {k: v.detach().numpy() for k, v in self.p.items()}
        np.savez_compressed(Path(dest) / "gnn.npz", **state)
        with np.load(active()[0] / "gnn.npz", allow_pickle=False) as bank:
            return sum(int(np.count_nonzero(bank[k] != v)) for k, v in state.items())
