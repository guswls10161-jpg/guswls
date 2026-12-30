"""Re-score the eight saved V23 rules using Qwen3-8B and the actual stage-2 adapter."""
import os
import sys
import argparse
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ["USE_TF"] = "0"
from team import BASE, Q, read, verify

sys.path.insert(0, str(BASE / "rdl_v21/qwen"))
from grammar21 import allowed, SYMBOLS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, help="Local Qwen3-8B model directory, otherwise fetch pinned HF revision")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit('Python -O is unsupported.')
    verify()
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("Requires a CUDA GPU with BF16 support. Run team.py for CPU inference.")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    adapter = Q / "adapters" / "stage2"
    cfg = read(adapter / "adapter_config.json")
    opt = dict(trust_remote_code=False, local_files_only=bool(args.base))
    if not args.base:
        opt["revision"] = cfg["revision"]
    source = str(args.base.resolve()) if args.base else cfg["base_model_name_or_path"]
    tok = AutoTokenizer.from_pretrained(source, **opt)
    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16, device_map=None,
                                                 use_safetensors=True, attn_implementation="sdpa", **opt)
    # Match the training environment: initialize RoPE on CPU and keep embedding/head there.
    model.requires_grad_(False)
    model.eval()
    model.config.use_cache = False
    for layer in [*model.model.layers, model.model.norm, model.model.rotary_emb]:
        layer.cuda()
    peft = PeftModel.from_pretrained(model, str(adapter), is_trainable=False, local_files_only=True).eval()
    assert sum(p.numel() for n, p in peft.named_parameters() if "lora_" in n) == 1212416
    protocol = read(Q / "protocol.json")
    prompt = tok.apply_chat_template([dict(role="user",content=protocol["questions"]["gen"])],
                                      add_generation_prompt=True, enable_thinking=False, tokenize=False)
    prefix = tok.encode(prompt, add_special_tokens=False)
    width = ((len(prefix) + 11 + 15) // 16) * 16
    tokens = {}
    for sym in SYMBOLS:
        token, = tok.encode(sym, add_special_tokens=False)
        tokens[sym] = token
    results = {}
    with torch.no_grad():
        head = model.lm_head.weight.index_select(0, torch.tensor(list(tokens.values()))).float().cuda()
        for row in read(Q / "gen2.json"):
            code = row["code"]
            ids = prefix + [tokens[c] for c in code[:11]]
            ids += [0] * (width - len(ids))
            hidden = model.model(inputs_embeds=model.model.embed_tokens(torch.tensor([ids])).cuda(), use_cache=False).last_hidden_state
            scores = torch.nn.functional.linear(hidden[0, len(prefix)-1:len(prefix)+11].float(), head)
            values = []
            for j, ch in enumerate(code):
                opts = allowed(code[:j])
                logits = scores[j, [SYMBOLS.index(c) for c in opts]] / protocol["temperature"]
                values.append(logits.log_softmax(dim=0)[opts.index(ch)])
            results[code] = torch.stack(values).sum().item()
    ref = {r["code"]:r["logp"] for r in read(Q / "rank.json")["gen2"]}
    for k in sorted(results, key=results.get, reverse=True):
        print(f"{k}   logp={results[k]:.6f}   archive={ref[k]:.6f}")
    winner = max(results, key=results.get)
    target = max(results, key=ref.get)
    print(f"Top rule: {winner}. Archive: {target}. Exact rank-1 match: {winner == target}")
    if winner != target:
        raise SystemExit("Ranking changed. Check GPU precision, library versions and base-model revision.")


if __name__ == "__main__":
    main()
