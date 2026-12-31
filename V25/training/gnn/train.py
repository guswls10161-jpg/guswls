"""Replay the three regional GNN updates from solver-generated feedback."""
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from model import Policy, loss

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEED = 251


def read_batch(name, count, seen):
    src = HERE / f"{name}.npz"
    with np.load(src, allow_pickle=False) as arrays:
        ids = arrays["ids"].tolist()
        tensors = tuple(torch.from_numpy(arrays[k]) for k in ("X", "M", "valid", "Y", "Z"))
    if (len(ids) != count or len(set(ids)) != count or seen.intersection(ids)
            or any(k.startswith("f") for k in ids)):
        raise ValueError(f"Incorrect training split: {name}")
    seen.update(ids)
    for tensor, shape in zip(tensors, [(32, 14), (32, 32), (32, 1), (2,), (32, 2)]):
        if tensor.shape != (count, 6, *shape) or not torch.isfinite(tensor).all():
            raise ValueError(f"Incorrect array: {name}")
    return tensors, hashlib.sha256(src.read_bytes()).hexdigest()


def compare(weights, reference):
    if not reference.is_file():
        return None
    with np.load(reference, allow_pickle=False) as published:
        if set(published) != set(weights):
            raise ValueError(f"Parameter keys differ: {reference.name}")
        return max(float(np.abs(weights[k] - published[k]).max()) for k in weights)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    model = Policy(edges=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.001)
    output = ROOT / "runs" / ("gnn_fit_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir(parents=True, exist_ok=False)
    print("Output", output)
    batches, seen = [], set()
    log = dict(seed=SEED, torch=torch.__version__, numpy=np.__version__, inputs={}, rounds=[])
    for r, (name, count, epochs) in enumerate(
            [("train1", 49, 64), ("train2", 49, 64), ("adapt", 41, 32)], 1):
        tensors, digest = read_batch(name, count, seen)
        batches.append(tensors)
        log["inputs"][name] = digest
        batch = tuple(torch.cat(parts) for parts in zip(*batches))
        # Preserve float32 operation order and AdamW moments from the original runs.
        uniform = torch.ones(count) / count
        if r == 1:
            weights = uniform
        elif r == 2:
            weights = torch.cat((0.35 * uniform, 0.65 * uniform))
        else:
            for group in optimizer.param_groups:
                group["lr"] = 0.0015
            weights = torch.cat([torch.full((n,), fraction / n)
                                 for n, fraction in [(49, .25), (49, .25), (41, .50)]])
        trace = []
        for _ in range(epochs):
            optimizer.zero_grad()
            objective = (loss(model, batch) * weights).sum()
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            trace.append(objective.item())
        arrays = {key: t.numpy() for key, t in model.state_dict().items()}
        reference = ROOT / "weights" / "GNN" / f"r{r}.npz"
        difference = compare(arrays, reference)
        np.savez(output / f"r{r}.npz", **arrays)
        log["rounds"].append(dict(round=r, boards=len(seen), epochs=epochs,
                                  lr=optimizer.param_groups[0]["lr"], loss=trace,
                                  max_abs_diff=difference))
        (output / "training.json").write_text(json.dumps(log, indent=2, allow_nan=False), encoding="utf8")
        print(f"Round {r} | loss {trace[0]:.6f} -> {trace[-1]:.6f} | max_abs_diff={difference}", flush=True)


if __name__ == "__main__":
    main()
