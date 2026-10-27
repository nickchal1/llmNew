"""
Train the MLA GPT.
On Modal (B200):      modal run gpt/modal_app.py::train            (see modal_app.py)
Any CUDA GPU:         python gpt/train.py                         (125m on FineWeb-Edu, ~10B tokens)
Resume:               python gpt/train.py --resume
Laptop smoke test:    python gpt/train.py --model tiny --data tinystories --batch_size 4 --seq_len 256 \
                          --grad_accum 1 --max_iters 50 --eval_interval 25 --no_compile
"""
import argparse
import math
import os
import time
from dataclasses import asdict

import numpy as np
import tiktoken
import torch

from model import GPT, GPTConfig, PRESETS

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="125m", choices=PRESETS.keys())
    p.add_argument("--data", default="fineweb", help="folder under --data_root holding train.bin and val.bin")
    p.add_argument("--data_root", default=os.path.join(HERE, "..", "data"))
    p.add_argument("--out_dir", default=os.path.join(HERE, "..", "checkpoints"))
    # 64 x 1024 tokens x 8 accumulation = 524,288 tokens per step; 19,000 steps ~= 10B tokens
    p.add_argument("--max_iters", type=int, default=19000)
    p.add_argument("--batch_size", type=int, default=64)     # sequences per micro-batch
    p.add_argument("--grad_accum", type=int, default=8)      # micro-batches per optimizer step
    p.add_argument("--seq_len", type=int, default=1024)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min_lr", type=float, default=6e-5)
    p.add_argument("--warmup_iters", type=int, default=700)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--eval_interval", type=int, default=500)
    p.add_argument("--eval_iters", type=int, default=20)
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--no_compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--sample_prompt", default="The most important thing to know about the ocean is")
    # Mixture of Experts: override the preset (e.g. --model 125m --n_routed_experts 32 --n_active_experts 4)
    for name, typ in MOE_FLAGS.items():
        p.add_argument(f"--{name}", type=typ, default=None)
    return p.parse_args(argv)


MOE_FLAGS = {"n_routed_experts": int, "n_shared_experts": int, "n_active_experts": int,
             "moe_hidden": int, "n_dense_layers": int, "moe_bias_update_rate": float}


def get_batch(data, batch_size, seq_len, device):
    ix = np.random.randint(0, len(data) - seq_len - 1, size=batch_size)
    x = torch.from_numpy(np.stack([data[i:i + seq_len] for i in ix]).astype(np.int64))
    y = torch.from_numpy(np.stack([data[i + 1:i + 1 + seq_len] for i in ix]).astype(np.int64))
    if device == "cuda":
        # pinned memory lets the copy to the GPU overlap with compute
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def lr_at(it, args):
    """linear warmup, then cosine decay to min_lr"""
    if it < args.warmup_iters:
        return args.lr * (it + 1) / args.warmup_iters
    progress = min(1.0, (it - args.warmup_iters) / max(1, args.max_iters - args.warmup_iters))
    return args.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (args.lr - args.min_lr)


@torch.no_grad()
def estimate_loss(model, splits, args, device, autocast):
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(args.eval_iters)
        for k in range(args.eval_iters):
            x, y = get_batch(data, args.batch_size, args.seq_len, device)
            with autocast():
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def main(argv=None, on_checkpoint=None):
    """on_checkpoint: optional callback run after each checkpoint save (Modal uses it to commit the volume)"""
    args = parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, f"ckpt_{args.model}_{args.data}.pt")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True   # TF32 for any fp32 matmuls left over
        torch.backends.cudnn.allow_tf32 = True

    # memory-mapped: the multi-GB file is read from disk on demand, not loaded into RAM
    data_dir = os.path.join(args.data_root, args.data)
    train_data = np.memmap(os.path.join(data_dir, "train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(os.path.join(data_dir, "val.bin"), dtype=np.uint16, mode="r")
    print(f"train tokens: {len(train_data):,} | val tokens: {len(val_data):,}")

    # mixed precision: matmuls in bf16, master weights and optimizer state stay fp32
    pt_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    def autocast():
        return torch.autocast(device_type=device, dtype=pt_dtype, enabled=args.dtype != "float32")

    start_iter, best_val = 0, float("inf")
    ckpt = None
    if args.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        cfg = GPTConfig(**ckpt["config"])
    else:
        moe = {k: getattr(args, k) for k in MOE_FLAGS if getattr(args, k) is not None}
        cfg = GPTConfig(max_seq_len=args.seq_len, **{**PRESETS[args.model], **moe})
    model = GPT(cfg).to(device)
    optimizers = model.configure_optimizers(args.lr, args.weight_decay, (0.9, 0.95), fused=device == "cuda")
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        for opt, state in zip(optimizers, ckpt["optimizers"]):
            opt.load_state_dict(state)
        start_iter, best_val = ckpt["iter"] + 1, ckpt["best_val"]
        print(f"resumed from iter {ckpt['iter']} (best val {best_val:.3f})")
        del ckpt

    raw_model = model   # uncompiled reference: used for saving and for sampling with the KV cache
    if device == "cuda" and not args.no_compile:
        print("compiling model (takes a minute or two)...")
        model = torch.compile(model)

    n_params = raw_model.num_params()
    n_emb = raw_model.tok_emb.weight.numel()
    tokens_per_iter = args.batch_size * args.grad_accum * args.seq_len
    print(f"device: {device} | dtype: {args.dtype} | model: {args.model}")
    print(f"params: {n_params / 1e6:.1f}M ({(n_params - n_emb) / 1e6:.1f}M excluding embeddings)")
    if cfg.n_routed_experts > 0:
        print(f"MoE: {cfg.n_routed_experts} experts, {cfg.n_active_experts} active + {cfg.n_shared_experts} shared "
              f"| active params per token: {raw_model.num_active_params() / 1e6:.1f}M")
    print(f"tokens per step: {tokens_per_iter:,} | total: {tokens_per_iter * args.max_iters / 1e9:.2f}B")

    enc = tiktoken.get_encoding("gpt2")
    splits = {"train": train_data, "val": val_data}
    model.train()
    t0 = time.time()

    for it in range(start_iter, args.max_iters + 1):
        lr = lr_at(it, args)
        for opt in optimizers:
            for g in opt.param_groups:
                g["lr"] = lr

        if it % args.eval_interval == 0 and (it > start_iter or it == 0) or it == args.max_iters:
            losses = estimate_loss(model, splits, args, device, autocast)
            print(f"--- step {it}: train {losses['train']:.3f} | val {losses['val']:.3f}", flush=True)
            best_val = min(best_val, losses["val"])
            torch.save({"model": raw_model.state_dict(), "optimizers": [o.state_dict() for o in optimizers],
                        "config": asdict(cfg), "iter": it, "best_val": best_val}, ckpt_path)
            if on_checkpoint is not None:
                on_checkpoint()
            raw_model.eval()
            prompt = torch.tensor([enc.encode(args.sample_prompt)], device=device)
            with autocast():
                sample = raw_model.generate(prompt, 60, temperature=0.8, top_k=50)
            print("    " + enc.decode(sample[0].tolist()).replace("\n", " "), flush=True)
            raw_model.train()
            t0 = time.time()   # don't count eval time in throughput

        if it == args.max_iters:
            break

        # gradient accumulation: several micro-batches add up to one large effective batch
        for _ in range(args.grad_accum):
            x, y = get_batch(train_data, args.batch_size, args.seq_len, device)
            with autocast():
                _, loss = model(x, y)
            (loss / args.grad_accum).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        for opt in optimizers:
            opt.step()
            opt.zero_grad(set_to_none=True)
        imbalance = raw_model.update_moe_bias()   # no-op (None) for dense models

        if it % args.log_interval == 0:
            loss_val = loss.item()   # forces a GPU sync so the timing is real
            dt = time.time() - t0
            t0 = time.time()
            n = 1 if it % args.eval_interval == 0 else args.log_interval
            tok_s = tokens_per_iter * n / dt
            remaining = (args.max_iters - it) * tokens_per_iter / tok_s / 3600
            moe_info = f" | expert load max/mean {imbalance.item():.2f}" if imbalance is not None else ""
            print(f"step {it:6d} | loss {loss_val:.3f} | lr {lr:.2e} | grad norm {norm:.2f} "
                  f"| {tok_s / 1000:.0f}k tok/s | ~{remaining:.1f}h left{moe_info}", flush=True)

    print(f"done. best val loss {best_val:.3f}, checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
