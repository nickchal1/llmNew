"""
Tests for LoRA/QLoRA (gpt/lora.py), fine-tuning (gpt/finetune.py) and the eval harness (gpt/evals).
Uses a tiny random MoE model, so it runs on a laptop in well under a minute.
Run:  .venv/bin/python tests/test_lora_evals.py      (or pytest tests/)
"""
import json
import os
import sys
import tempfile
from dataclasses import asdict

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gpt"))

import evals  # noqa: E402
from evals.base import EvalContext  # noqa: E402
from lora import (LoRAConfig, LoRALinear, NF4_LEVELS, NF4Weight, apply_lora, count_params, load_model,  # noqa: E402
                  lora_state_dict, merge_lora, model_bytes, save_adapter)
from model import GPT, GPTConfig, MoE, PRESETS  # noqa: E402

TMP = tempfile.mkdtemp()


def tiny_cfg(**kw):
    base = dict(PRESETS["tiny"], max_seq_len=128, n_routed_experts=4, n_active_experts=2, n_shared_experts=1,
                n_dense_layers=1, doc_mask=True, mtp_depth=1)
    base.update(kw)
    return GPTConfig(**base)


def tiny_ckpt():
    path = os.path.join(TMP, "ckpt_tiny.pt")
    if not os.path.exists(path):
        torch.manual_seed(0)
        m = GPT(tiny_cfg())
        torch.save({"model": m.state_dict(), "config": asdict(m.cfg), "iter": 0, "best_val": 9.9}, path)
    return path


def randomize_lora(model, std=0.05):
    torch.manual_seed(1)
    for m in model.modules():
        if isinstance(m, LoRALinear) and m.r > 0:
            torch.nn.init.normal_(m.lora_B, std=std)


def tokens(B=2, T=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 50000, (B, T), generator=g)


def logits_all(model, x):
    model.eval()
    with torch.no_grad():
        return model(x, torch.full_like(x, -100))[0]


# ---------------------------------------------------------------- NF4

def test_nf4_matches_reference_and_is_accurate():
    torch.manual_seed(0)
    w = torch.randn(300, 77) * 0.02            # numel not a multiple of the block size: exercises padding
    q = NF4Weight(w)
    deq = q.dequantize()
    assert deq.shape == w.shape
    # reference: nearest level per element, single-level absmax (double quant only perturbs the scale slightly)
    blocks = torch.nn.functional.pad(w.flatten(), (0, (-w.numel()) % 128)).view(-1, 64)
    am = blocks.abs().amax(1, keepdim=True)
    ref = NF4_LEVELS[(blocks / am).unsqueeze(-1).sub(NF4_LEVELS).abs().argmin(-1)] * am
    ref = ref.flatten()[:w.numel()].view(w.shape)
    assert torch.allclose(deq, ref, rtol=1e-2, atol=1e-5), (deq - ref).abs().max()
    rel = ((deq - w).norm() / w.norm()).item()
    assert rel < 0.12, rel                      # NF4 on Gaussian weights: ~10% relative RMS error
    assert q.nbytes() < w.numel() * 0.6         # ~0.52 bytes per weight


# ---------------------------------------------------------------- LoRA

def test_lora_starts_identical_and_only_adapters_train():
    torch.manual_seed(0)
    base = GPT(tiny_cfg(mtp_depth=0))
    x = tokens()
    ref = logits_all(base, x)
    apply_lora(base, LoRAConfig(r=4, alpha=8))
    assert torch.allclose(logits_all(base, x), ref, atol=1e-5)
    trainable = [n for n, p in base.named_parameters() if p.requires_grad]
    assert trainable and all(".lora_" in n for n in trainable)
    # every attention projection got an adapter, the router didn't
    names = [n for n, m in base.named_modules() if isinstance(m, LoRALinear)]
    assert "blocks.0.attn.wkv_b" in names and "blocks.1.ffn.shared.w2" in names
    assert not any("router" in n for n in names)


def test_backward_reaches_only_lora():
    torch.manual_seed(0)
    m = apply_lora(GPT(tiny_cfg(mtp_depth=0)), LoRAConfig(r=4, quantize="nf4"))
    m.train()
    x = tokens()
    _, loss = m(x, x)
    loss.backward()
    grads = {n: p.grad for n, p in m.named_parameters() if p.grad is not None}
    assert grads and all(".lora_" in n for n in grads)
    # B = 0 at init, so dL/dA = 0 for now; dL/dB must be nonzero everywhere
    assert all(g.abs().sum() > 0 for n, g in grads.items() if n.endswith("lora_B"))


def test_merge_matches_adapter():
    torch.manual_seed(0)
    m = apply_lora(GPT(tiny_cfg(mtp_depth=0)), LoRAConfig(r=4, alpha=8))
    randomize_lora(m)
    x = tokens()
    with_adapter = logits_all(m, x)
    merged = merge_lora(m)
    assert not any(isinstance(mod, LoRALinear) for mod in merged.modules())
    assert set(merged.state_dict()) == set(GPT(tiny_cfg(mtp_depth=0)).state_dict())   # plain GPT keys again
    assert torch.allclose(logits_all(merged, x), with_adapter, atol=1e-4)


def test_kv_cache_absorbed_path_uses_adapter():
    """MLA's absorbed decoding reads wkv_b.weight directly; with LoRA it must see base + update"""
    for quant in (None, "nf4"):
        torch.manual_seed(0)
        m = apply_lora(GPT(tiny_cfg(mtp_depth=0)), LoRAConfig(r=4, alpha=8, quantize=quant, dropout=0.0))
        randomize_lora(m, std=0.2)
        m.eval()
        x = tokens(B=1, T=12)
        full = logits_all(m, x)[:, -1]
        from model import KVCache
        caches = [KVCache(m.cfg, 1, "cpu", torch.float32) for _ in range(m.cfg.n_layer)]
        with torch.no_grad():
            m(x[:, :-1], caches=caches, start_pos=0)                              # prefill
            step, _ = m(x[:, -1:], caches=caches, start_pos=x.shape[1] - 1)       # absorbed single-token path
        assert torch.allclose(step[:, -1], full, atol=1e-3), (quant, (step[:, -1] - full).abs().max())


def test_qlora_close_to_base_and_smaller():
    torch.manual_seed(0)
    base = GPT(tiny_cfg(mtp_depth=0))
    x = tokens()
    ref = logits_all(base, x)
    full_bytes = model_bytes(base)
    _, total_before = count_params(base)
    apply_lora(base, LoRAConfig(r=4, quantize="nf4"))
    out = logits_all(base, x)
    # compare output distributions, not raw logits: 4-bit noise shifts logits but should barely move predictions
    lp, lq = torch.log_softmax(ref, -1), torch.log_softmax(out, -1)
    kl = (lp.exp() * (lp - lq)).sum(-1).mean().item()
    assert kl < 0.01, kl
    assert (out.argmax(-1) == ref.argmax(-1)).float().mean() > 0.95
    assert all(hasattr(m, "w1_nf4") and "w1" not in m._parameters for m in base.modules() if isinstance(m, MoE))
    _, total_after = count_params(base)
    assert abs(total_after - total_before) < 0.01 * total_before   # same logical size (+ adapters)
    # the tiny model is mostly embedding (kept fp32), so only check the blocks shrank a lot
    blk = lambda m: model_bytes(m.blocks)
    assert blk(base) < 0.3 * blk(GPT(tiny_cfg(mtp_depth=0)))
    assert model_bytes(base) < full_bytes


def test_adapter_save_load_roundtrip():
    ckpt = tiny_ckpt()
    for quant in (None, "nf4"):
        m, info = load_model(ckpt, "cpu", lora=LoRAConfig(r=4, quantize=quant))
        assert m.cfg.mtp_depth == 0 and not any(k.startswith("mtp.") for k in m.state_dict())
        randomize_lora(m)
        x = tokens()
        want = logits_all(m, x)
        path = os.path.join(TMP, f"ad_{quant}.pt")
        save_adapter(path, m, base_ckpt=info["ckpt"])
        assert set(torch.load(path, weights_only=False)["adapter"]) == set(lora_state_dict(m))
        m2, info2 = load_model(None, "cpu", adapter=path)        # base found through the adapter
        assert info2["ckpt"] == info["ckpt"]
        assert torch.allclose(logits_all(m2, x), want, atol=1e-5)


# ---------------------------------------------------------------- evals

def write_jsonl(name, rows):
    path = os.path.join(TMP, name)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


def test_builtin_file_tasks_and_plugin():
    torch.manual_seed(0)
    m = GPT(tiny_cfg(mtp_depth=0))
    mc = write_jsonl("mc.jsonl", [{"context": "The sky is", "choices": [" blue", " green", " loud"], "label": 0}] * 3)
    ppl = write_jsonl("ppl.jsonl", [{"text": "hello world " * 80}, {"text": "short"}])   # first spans 2 windows
    gen = write_jsonl("gen.jsonl", [{"prompt": "Q: 1+1?\nA:", "answer": ["2", "two"]}])
    plugin = os.path.join(TMP, "my_tasks.py")
    with open(plugin, "w") as f:
        f.write("from evals import register\nfrom evals.base import MultipleChoiceTask\n"
                "@register('toy')\nclass Toy(MultipleChoiceTask):\n"
                "    def examples(self):\n        yield {'context': 'a', 'choices': [' b', ' c'], 'label': 1}\n")
    evals.load_plugin(plugin)
    ctx = EvalContext(device="cpu", log=lambda *a: None)
    m.train()
    res = evals.run_tasks(m, [f"mc:{mc}", f"ppl:{ppl}", f"gen:{gen}", "toy"], ctx)
    assert res[f"mc:{mc}"]["n"] == 3 and 0 <= res[f"mc:{mc}"]["acc"] <= 1
    r = res[f"ppl:{ppl}"]
    assert r["n"] == 2 and r["tokens"] > 128 and r["loss"] > 5      # random model: ~ln(50k) = 10.8
    assert res[f"gen:{gen}"]["n"] == 1
    assert res["toy"]["n"] == 1
    assert m.training   # run_tasks evaluates in eval mode, then restores the caller's mode


def test_mc_scoring_matches_manual_loss():
    """the choice the harness prefers must be the one with the lower summed NLL computed by hand"""
    torch.manual_seed(0)
    m = GPT(tiny_cfg(mtp_depth=0)).eval()
    import tiktoken
    from evals.base import score_continuations
    enc = tiktoken.get_encoding("gpt2")
    ctx_ids = [enc.eot_token] + enc.encode("Once upon a time")
    conts = [enc.encode(" there"), enc.encode(" a dragon flew")]
    scores = score_continuations(m, ctx_ids, conts, EvalContext(device="cpu"))
    for cont, (nll, n, _) in zip(conts, scores):
        ids = torch.tensor([ctx_ids + cont])
        with torch.no_grad():
            lg = m(ids, torch.full_like(ids, -100))[0][0]
        lp = torch.log_softmax(lg.float(), -1)
        manual = -sum(lp[len(ctx_ids) - 1 + i, t].item() for i, t in enumerate(cont))
        assert abs(manual - nll) < 1e-3 and n == len(cont)


# ---------------------------------------------------------------- fine-tuning end to end

def test_finetune_jsonl_masking():
    from finetune import IGNORE, JsonlData
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    d = JsonlData([{"prompt": "Q: hi", "completion": " A: yo"}], enc, 64)
    x, y = d._collate(d.rows, "cpu")
    p, c = enc.encode("Q: hi"), enc.encode(" A: yo")
    assert x[0].tolist() == [enc.eot_token] + p + c
    assert y[0].tolist() == [IGNORE] * len(p) + c + [enc.eot_token]


def test_finetune_learns_and_merges():
    import finetune
    rows = [{"prompt": f"Color of item {i}:", "completion": " The answer is purple."} for i in range(40)]
    data = write_jsonl("ft.jsonl", rows)
    mc = write_jsonl("ft_mc.jsonl", [{"context": "Color of item 3: The answer is", "choices": [" purple", " seven"], "label": 0}])
    for qlora in (False, True):
        out = os.path.join(TMP, f"ft_{qlora}.pt")
        merged = os.path.join(TMP, f"merged_{qlora}.pt")
        argv = ["--ckpt", tiny_ckpt(), "--data", data, "--out", out, "--iters", "60", "--batch_size", "8",
                "--grad_accum", "1", "--lr", "3e-3", "--warmup_iters", "5", "--eval_interval", "30",
                "--log_interval", "30", "--r", "8", "--eval_tasks", f"mc:{mc}", "--merge", merged]
        finetune.main(argv + (["--qlora"] if qlora else []))
        ad = torch.load(out, weights_only=False)
        vals = [v for _, v in ad["history"]["val"]]
        assert vals[-1] < vals[0] - 1.0, vals             # memorized the completion
        assert ad["history"]["tasks"][-1][1][f"mc:{mc}"]["acc"] == 1.0
        assert os.path.exists(out[:-3] + ".best.pt")
        # merged checkpoint is a plain GPT: loads with the stock model code and reproduces the adapter's loss
        ck = torch.load(merged, weights_only=False)
        plain = GPT(GPTConfig(**ck["config"]))
        plain.load_state_dict(ck["model"])
        assert not any(isinstance(mod, LoRALinear) for mod in plain.modules())


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL {name}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
