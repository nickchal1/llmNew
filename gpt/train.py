"""
Train the MLA GPT.
On Modal (B200):      modal run gpt/modal_app.py::train            (see modal_app.py)
Any CUDA GPU:         python gpt/train.py                         (125m on FineWeb-Edu, ~10B tokens)
Several GPUs:         torchrun --standalone --nproc_per_node=8 gpt/train.py   (same global batch, split across GPUs)
Resume:               python gpt/train.py --resume
FP8 matmuls (B200/H100, needs torchao):  python gpt/train.py --fp8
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
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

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
    p.add_argument("--mtp_depth", type=int, default=0, help="extra tokens ahead to predict (0 = off)")
    p.add_argument("--mtp_weight", type=float, default=0.3)
    p.add_argument("--fp8", action="store_true", help="FP8 matmuls for the large block linears (torchao)")
    p.add_argument("--fp8_recipe", default="tensorwise", choices=["tensorwise", "rowwise", "rowwise_with_gw_hp"])
    p.add_argument("--no_compile", action="store_true")
    p.add_argument("--doc_mask", action="store_true", help="don't let attention cross <|endoftext|> boundaries")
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
    if device.startswith("cuda"):
        # pinned memory lets the copy to the GPU overlap with compute
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def lr_at(it, args):
    """linear warmup, then cosine decay to min_lr"""
    if it < args.warmup_iters:
        return args.lr * (it + 1) / args.warmup_iters
    progress = min(1.0, (it - args.warmup_iters) / max(1, args.max_iters - args.warmup_iters))
    return args.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (args.lr - args.min_lr)


FP8_MIN_DIM = 512   # below this, casting/scaling overhead outweighs the faster FP8 matmul


def fp8_filter(module, fqn):
    """
    FP8 only pays off on big matmuls: with the 125m preset that is wo and the SwiGLU w1/w2/w3.
    The small MLA projections (wq_a/wq_b/wkv_a/wkv_b, 256-384 wide) stay bf16, and so does the
    tied embedding/lm_head. FP8 kernels also need both dims divisible by 16.
    """
    return (fqn.startswith("blocks.") and isinstance(module, torch.nn.Linear)
            and min(module.in_features, module.out_features) >= FP8_MIN_DIM
            and module.in_features % 16 == 0 and module.out_features % 16 == 0)


def maybe_convert_fp8(model, recipe, device):
    """
    Swap selected nn.Linear layers for torchao's Float8Linear (in place).
    Float8Linear keeps the original bf16/fp32 weight Parameter and only casts to FP8 inside the matmul,
    so Muon, the absorbed KV-cache path and checkpoint keys are unchanged; checkpoints load into the plain model.
    """
    if device != "cuda" or torch.cuda.get_device_capability() < (8, 9):
        print("warning: --fp8 needs a CUDA GPU with compute capability >= 8.9 (H100/B200); continuing in bf16")
        return model
    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    except ImportError:
        print("warning: --fp8 needs torchao (pip install torchao); continuing in bf16")
        return model
    convert_to_float8_training(model, module_filter_fn=fp8_filter,
                               config=Float8LinearConfig.from_recipe_name(recipe))
    n = sum(type(m).__name__ == "Float8Linear" for m in model.modules())
    print(f"fp8: converted {n} linear layers ({recipe} scaling)")
    return model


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
        mean = losses.mean().to(device)
        if dist.is_initialized():
            dist.all_reduce(mean, op=dist.ReduceOp.AVG)   # every GPU evaluated different batches
        out[name] = mean.item()
    model.train()
    return out


def main(argv=None, on_checkpoint=None):
    """on_checkpoint: optional callback run after each checkpoint save (Modal uses it to commit the volume)"""
    args = parse_args(argv)
    ddp = "RANK" in os.environ   # started by torchrun: one process per GPU
    if ddp:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
        assert args.grad_accum % world == 0, f"--grad_accum ({args.grad_accum}) must be divisible by {world} GPUs"
    else:
        rank, world = 0, 1
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    master = rank == 0   # only one process logs, saves and samples
    log = print if master else (lambda *a, **k: None)
    device_type = device.split(":")[0]
    if device_type == "cuda" and args.batch_size > 32:
        mem_gb = torch.cuda.get_device_properties(device).total_memory / 1e9
        if mem_gb < 100:
            # 80GB GPUs (H100): smaller micro-batches, more of them; the global batch is unchanged
            factor = args.batch_size // 32
            args.batch_size, args.grad_accum = 32, args.grad_accum * factor
            log(f"{mem_gb:.0f}GB GPU: micro-batch 32, grad_accum {args.grad_accum}")
    grad_accum = args.grad_accum // world   # micro-batches per GPU; the global batch stays the same
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, f"ckpt_{args.model}_{args.data}.pt")
    if device_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True   # TF32 for any fp32 matmuls left over
        torch.backends.cudnn.allow_tf32 = True

    # memory-mapped: the multi-GB file is read from disk on demand, not loaded into RAM
    data_dir = os.path.join(args.data_root, args.data)
    train_data = np.memmap(os.path.join(data_dir, "train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(os.path.join(data_dir, "val.bin"), dtype=np.uint16, mode="r")
    log(f"train tokens: {len(train_data):,} | val tokens: {len(val_data):,}")

    # mixed precision: matmuls in bf16, master weights and optimizer state stay fp32
    pt_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    def autocast():
        return torch.autocast(device_type=device_type, dtype=pt_dtype, enabled=args.dtype != "float32")

    start_iter, best_val = 0, float("inf")
    ckpt = None
    if args.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        cfg = GPTConfig(**ckpt["config"])
    else:
        moe = {k: getattr(args, k) for k in MOE_FLAGS if getattr(args, k) is not None}
        cfg = GPTConfig(max_seq_len=args.seq_len, doc_mask=args.doc_mask, mtp_depth=args.mtp_depth,
                        mtp_weight=args.mtp_weight, **{**PRESETS[args.model], **moe})
    model = GPT(cfg).to(device)
    if args.fp8:
        model = maybe_convert_fp8(model, args.fp8_recipe, device_type)
        if args.no_compile:
            log("warning: FP8 without torch.compile is usually slower than bf16")
    optimizers = model.configure_optimizers(args.lr, args.weight_decay, (0.9, 0.95), fused=device_type == "cuda")
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        for opt, state in zip(optimizers, ckpt["optimizers"]):
            opt.load_state_dict(state)
        start_iter, best_val = ckpt["iter"] + 1, ckpt["best_val"]
        log(f"resumed from iter {ckpt['iter']} (best val {best_val:.3f})")
        del ckpt

    raw_model = model   # uncompiled reference: used for saving and for sampling with the KV cache
    if device_type == "cuda" and not args.no_compile:
        log("compiling model (takes a minute or two)...")
        model = torch.compile(model)
    if ddp:
        # also copies GPU 0's initial weights to every GPU. broadcast_buffers=False: the MoE load
        # counters are per-GPU and get summed explicitly before each bias update
        model = DDP(model, device_ids=[local_rank] if device_type == "cuda" else None, broadcast_buffers=False)

    n_params = raw_model.num_params()
    n_emb = raw_model.tok_emb.weight.numel()
    tokens_per_iter = args.batch_size * args.grad_accum * args.seq_len
    log(f"device: {device_type} x {world} | dtype: {args.dtype} | model: {args.model}")
    log(f"params: {n_params / 1e6:.1f}M ({(n_params - n_emb) / 1e6:.1f}M excluding embeddings)")
    if cfg.n_routed_experts > 0:
        log(f"MoE: {cfg.n_routed_experts} experts, {cfg.n_active_experts} active + {cfg.n_shared_experts} shared "
              f"| active params per token: {raw_model.num_active_params() / 1e6:.1f}M")
    log(f"tokens per step: {tokens_per_iter:,} | total: {tokens_per_iter * args.max_iters / 1e9:.2f}B")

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
            losses = estimate_loss(model, splits, args, device, autocast)   # all GPUs, averaged
            best_val = min(best_val, losses["val"])
            if master:
                print(f"--- step {it}: train {losses['train']:.3f} | val {losses['val']:.3f}", flush=True)
                # write then rename, so a crash or volume sync mid-save never leaves a half-written checkpoint
                torch.save({"model": raw_model.state_dict(), "optimizers": [o.state_dict() for o in optimizers],
                            "config": asdict(cfg), "iter": it, "best_val": best_val}, ckpt_path + ".tmp")
                os.replace(ckpt_path + ".tmp", ckpt_path)
                if on_checkpoint is not None:
                    on_checkpoint()
                raw_model.eval()
                prompt = torch.tensor([enc.encode(args.sample_prompt)], device=device)
                try:   # a sample is only a preview: never let it kill a long run (e.g. FP8 kernels with 1-token batches)
                    with autocast():
                        sample = raw_model.generate(prompt, 60, temperature=0.8, top_k=50)
                    print("    " + enc.decode(sample[0].tolist()).replace("\n", " "), flush=True)
                except Exception as e:
                    print(f"    (sample failed: {e})", flush=True)
                raw_model.train()
            t0 = time.time()   # don't count eval time in throughput

        if it == args.max_iters:
            break

        # gradient accumulation: several micro-batches add up to one large effective batch
        for micro in range(grad_accum):
            x, y = get_batch(train_data, args.batch_size, args.seq_len, device)
            if ddp:
                # average gradients across GPUs only once, after the last micro-batch
                model.require_backward_grad_sync = micro == grad_accum - 1
            with autocast():
                _, loss = model(x, y)
            (loss / grad_accum).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        for opt in optimizers:
            opt.step()
            opt.zero_grad(set_to_none=True)
        if ddp and cfg.n_routed_experts > 0:
            # sum expert token counts over all GPUs so every GPU makes the same bias update
            for name, buf in raw_model.named_buffers():
                if name.endswith("expert_load"):
                    dist.all_reduce(buf)
        imbalance = raw_model.update_moe_bias()   # no-op (None) for dense models

        if it % args.log_interval == 0:
            loss_val = loss.item()   # forces a GPU sync so the timing is real
            mtp_str = ""
            if cfg.mtp_depth:
                # show the plain next-token loss so it's comparable to runs without MTP
                loss_val = raw_model.last_losses["main"].item()
                mtp_str = f" | mtp {raw_model.last_losses['mtp'].item():.3f}"
            dt = time.time() - t0
            t0 = time.time()
            n = 1 if it % args.eval_interval == 0 else args.log_interval
            tok_s = tokens_per_iter * n / dt
            remaining = (args.max_iters - it) * tokens_per_iter / tok_s / 3600
            moe_info = f" | expert load max/mean {imbalance.item():.2f}" if imbalance is not None else ""
            log(f"step {it:6d} | loss {loss_val:.3f}{mtp_str} | lr {lr:.2e} | grad norm {norm:.2f} "
                  f"| {tok_s / 1000:.0f}k tok/s | ~{remaining:.1f}h left{moe_info}", flush=True)

    log(f"done. best val loss {best_val:.3f}, checkpoint: {ckpt_path}")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
