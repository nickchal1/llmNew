"""
LoRA / QLoRA fine-tuning of a pretrained checkpoint. Only the adapters train; the base stays frozen.

Data (--data):
  path/to/file.jsonl   one example per line: {"prompt": ..., "completion": ...}  (loss only on the completion)
                                          or {"text": ...}                          (loss on all of it)
                       held-out examples: --val_data other.jsonl, else the last --val_frac of the file
  <name>               a tokenized folder data/<name>/{train,val}.bin (continued pretraining / domain adaptation)

Writes the final adapter to --out and the lowest-val-loss snapshot to <out>.best.pt (a few MB each).

Examples:
  .venv/bin/python gpt/finetune.py --data data/qa.jsonl --out adapters/qa.pt                  # LoRA, r=16
  .venv/bin/python gpt/finetune.py --data data/qa.jsonl --qlora --out adapters/qa_q.pt         # QLoRA (NF4 base)
  .venv/bin/python gpt/finetune.py --data tinystories --targets attn --r 8 --iters 300
  .venv/bin/python gpt/finetune.py --data data/qa.jsonl --eval_tasks hellaswag,gen:data/qa_val.jsonl --eval_limit 300
  .venv/bin/python gpt/finetune.py --data data/qa.jsonl --merge checkpoints/ckpt_qa_merged.pt  # also export a plain GPT
"""
import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict

import numpy as np
import torch

import evals
from evals.base import EvalContext
from lora import (LoRAConfig, TARGET_PRESETS, count_params, default_device, load_model, merge_lora, model_bytes,
                  save_adapter)

HERE = os.path.dirname(os.path.abspath(__file__))
IGNORE = -100


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None, help="base checkpoint (default: newest in checkpoints/)")
    p.add_argument("--data", required=True)
    p.add_argument("--val_data", default=None)
    p.add_argument("--val_frac", type=float, default=0.05)
    p.add_argument("--data_root", default=os.path.join(HERE, "..", "data"))
    p.add_argument("--out", default=os.path.join(HERE, "..", "adapters", "adapter.pt"))
    # adapter
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--targets", default="all", help=f"preset ({', '.join(TARGET_PRESETS)}) or comma-separated regexes")
    p.add_argument("--qlora", action="store_true", help="store frozen base weights in NF4 (QLoRA)")
    p.add_argument("--no_quantize_experts", action="store_true", help="with --qlora: keep MoE experts full precision")
    # optimization
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--seq_len", type=int, default=None, help="default: the base model's max_seq_len")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--min_lr", type=float, default=2e-5)
    p.add_argument("--warmup_iters", type=int, default=50)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    # monitoring
    p.add_argument("--eval_interval", type=int, default=100)
    p.add_argument("--eval_iters", type=int, default=20)
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--eval_tasks", default="", help="benchmark tasks run at the end (and at --task_interval)")
    p.add_argument("--task_interval", type=int, default=0, help="also run --eval_tasks every N iters (0 = only at end)")
    p.add_argument("--eval_limit", type=int, default=500)
    p.add_argument("--plugin", action="append", default=[])
    p.add_argument("--merge", default=None, help="after training, write base+adapter merged into a plain checkpoint")
    return p.parse_args(argv)


# ---------------------------------------------------------------- data

class BinData:
    """random windows from a token file, like pretraining"""
    def __init__(self, path, seq_len):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len

    def batch(self, bs, device, rng):
        ix = rng.integers(0, len(self.data) - self.seq_len - 1, size=bs)
        x = np.stack([self.data[i:i + self.seq_len] for i in ix]).astype(np.int64)
        y = np.stack([self.data[i + 1:i + 1 + self.seq_len] for i in ix]).astype(np.int64)
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


class JsonlData:
    """
    prompt/completion pairs, rendered as  <eot> prompt completion <eot>  with targets masked (-100) on the prompt
    and on padding, so the loss only teaches the completion (and to stop with <eot>).
    """
    def __init__(self, examples, enc, seq_len):
        self.rows = []
        eot = enc.eot_token
        truncated = 0
        for ex in examples:
            if "text" in ex:
                prompt, completion = [], enc.encode_ordinary(ex["text"])
            else:
                prompt, completion = enc.encode_ordinary(ex["prompt"]), enc.encode_ordinary(ex["completion"])
            ids = [eot] + prompt + completion + [eot]
            tgt = [IGNORE] * (1 + len(prompt)) + completion + [eot]   # tgt[t] = label for predicting ids[t]
            if len(ids) > seq_len + 1:
                ids, tgt = ids[:seq_len + 1], tgt[:seq_len + 1]
                truncated += 1
            if any(t != IGNORE for t in tgt[1:]):
                self.rows.append((ids, tgt))
        if truncated:
            print(f"warning: {truncated} examples truncated to {seq_len + 1} tokens")
        assert self.rows, "no usable examples"

    def batch(self, bs, device, rng):
        picks = [self.rows[i] for i in rng.integers(0, len(self.rows), size=bs)]
        return self._collate(picks, device)

    def _collate(self, picks, device):
        T = max(len(ids) for ids, _ in picks) - 1
        x = torch.full((len(picks), T), 50256, dtype=torch.long)
        y = torch.full((len(picks), T), IGNORE, dtype=torch.long)
        for i, (ids, tgt) in enumerate(picks):
            x[i, :len(ids) - 1] = torch.tensor(ids[:-1])
            y[i, :len(ids) - 1] = torch.tensor(tgt[1:])
        return x.to(device), y.to(device)

    def batches(self, bs, device):
        """every example once, in order (for a deterministic val loss)"""
        for s in range(0, len(self.rows), bs):
            yield self._collate(self.rows[s:s + bs], device)


def load_data(args, enc, seq_len):
    if args.data.endswith(".jsonl"):
        examples = list(evals.tasks.read_jsonl(args.data))
        if args.val_data:
            val = list(evals.tasks.read_jsonl(args.val_data))
        else:
            random.Random(args.seed).shuffle(examples)
            n_val = max(1, int(len(examples) * args.val_frac)) if len(examples) > 1 else 0
            examples, val = examples[n_val:], examples[:n_val]
        print(f"examples: {len(examples)} train, {len(val)} val")
        return JsonlData(examples, enc, seq_len), (JsonlData(val, enc, seq_len) if val else None)
    folder = os.path.join(args.data_root, args.data)
    return BinData(os.path.join(folder, "train.bin"), seq_len), BinData(os.path.join(folder, "val.bin"), seq_len)


# ---------------------------------------------------------------- training

def lr_at(it, args):
    if it < args.warmup_iters:
        return args.lr * (it + 1) / args.warmup_iters
    progress = min(1.0, (it - args.warmup_iters) / max(1, args.iters - args.warmup_iters))
    return args.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (args.lr - args.min_lr)


@torch.no_grad()
def val_loss(model, val, args, device, autocast):
    if val is None:
        return None
    model.eval()
    total = count = 0
    if isinstance(val, JsonlData):
        it = val.batches(args.batch_size, device)
    else:
        rng = np.random.default_rng(1234)   # same windows every time, so successive evals are comparable
        it = (val.batch(args.batch_size, device, rng) for _ in range(args.eval_iters))
    for x, y in it:
        with autocast():
            _, loss = model(x, y)
        n = (y != IGNORE).sum().item()
        total += loss.item() * n
        count += n
    model.train()
    return total / max(1, count)


def main(argv=None):
    args = parse_args(argv)
    for path in args.plugin:
        evals.load_plugin(path)
    task_specs = [s for s in args.eval_tasks.split(",") if s]
    for s in task_specs:
        evals.build_task(s)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = default_device()
    dev_type = device.split(":")[0]
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": None,
             "auto": torch.bfloat16 if dev_type == "cuda" else None}[args.dtype]
    def autocast():
        return torch.autocast(device_type=dev_type, dtype=dtype or torch.float32, enabled=dtype is not None)

    lcfg = LoRAConfig(r=args.r, alpha=args.alpha, dropout=args.lora_dropout, targets=args.targets,
                      quantize="nf4" if args.qlora else None, quantize_experts=not args.no_quantize_experts)
    # build + quantize on CPU, then move: NF4 packing needs the full-precision weights only briefly
    model, info = load_model(args.ckpt, "cpu", lora=lcfg, max_seq_len=args.seq_len)
    model = model.to(device)
    seq_len = model.cfg.max_seq_len
    trainable, total = count_params(model)
    print(f"base: {os.path.basename(info['ckpt'])} (step {info['iter']}, val {info['best_val']})")
    print(f"{'QLoRA' if args.qlora else 'LoRA'} r={args.r} alpha={args.alpha} | trainable {trainable / 1e6:.2f}M "
          f"of {total / 1e6:.1f}M ({100 * trainable / total:.2f}%) | weights in memory {model_bytes(model) / 2**20:.0f} MiB")

    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    train, val = load_data(args, enc, seq_len)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay,
                            fused=dev_type == "cuda")
    scaler = torch.amp.GradScaler(enabled=dtype == torch.float16)
    fwd = torch.compile(model) if args.compile and dev_type == "cuda" else model

    ctx = EvalContext(device=device, limit=args.eval_limit, dtype=dtype, data_root=args.data_root)
    history = {"val": [], "tasks": []}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    best = float("inf")

    best_path = args.out[:-3] + ".best.pt" if args.out.endswith(".pt") else args.out + ".best"

    def checkpoint(path, it, vl):
        save_adapter(path, model, base_ckpt=info["ckpt"], iter=it, val_loss=vl,
                     train_args=vars(args), history=history)
        print(f"    saved adapter -> {path}")

    model.train()
    t0 = time.time()
    for it in range(args.iters + 1):
        if it % args.eval_interval == 0 or it == args.iters:
            vl = val_loss(model, val, args, device, autocast)
            if vl is not None:
                history["val"].append((it, vl))
                print(f"--- iter {it}: val loss {vl:.4f}", flush=True)
                if it > 0 and vl < best:
                    best = vl
                    checkpoint(best_path, it, vl)
            t0 = time.time()
        if task_specs and it > 0 and ((args.task_interval and it % args.task_interval == 0) or it == args.iters):
            res = evals.run_tasks(model, task_specs, ctx)
            history["tasks"].append((it, res))
        if it == args.iters:
            break

        lr = lr_at(it, args)
        for g in opt.param_groups:
            g["lr"] = lr
        for _ in range(args.grad_accum):
            x, y = train.batch(args.batch_size, device, rng)
            with autocast():
                _, loss = fwd(x, y)
            scaler.scale(loss / args.grad_accum).backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

        if it % args.log_interval == 0:
            dt = (time.time() - t0) / (1 if it % args.eval_interval == 0 else args.log_interval)
            t0 = time.time()
            print(f"iter {it:5d} | loss {loss.item():.4f} | lr {lr:.2e} | grad norm {norm:.3f} | {dt * 1000:.0f} ms/iter",
                  flush=True)

    # final weights (with the end-of-run benchmark results in history); the best-val snapshot is in best_path
    checkpoint(args.out, args.iters, history["val"][-1][1] if history["val"] else None)
    print(f"done. best val loss {best:.4f}" if best < float("inf") else "done.")
    if history["tasks"]:
        print(json.dumps(history["tasks"][-1][1], indent=1))

    if args.merge:
        # merge into the full-precision base (also for QLoRA adapters)
        merged, _ = load_model(info["ckpt"], "cpu", adapter=args.out, quantize=None)
        merged = merge_lora(merged)
        torch.save({"model": merged.state_dict(), "config": asdict(merged.cfg), "iter": info["iter"],
                    "best_val": best, "adapter": os.path.abspath(args.out)}, args.merge)
        print(f"merged checkpoint -> {args.merge} (loads with sample.py / hellaswag.py / evaluate.py)")


if __name__ == "__main__":
    main()
