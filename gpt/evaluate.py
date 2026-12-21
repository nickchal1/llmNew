"""
Evaluate a base checkpoint, a base + LoRA/QLoRA adapter, or a merged checkpoint on any registered tasks.

  .venv/bin/python gpt/evaluate.py --tasks hellaswag,lambada --limit 500
  .venv/bin/python gpt/evaluate.py --tasks val_loss:tinystories,ppl:data/notes.txt
  .venv/bin/python gpt/evaluate.py --adapter adapters/chat.pt --tasks gen:data/qa_val.jsonl,hellaswag
  .venv/bin/python gpt/evaluate.py --adapter adapters/chat.pt --compare_base --tasks hellaswag --limit 1000
  .venv/bin/python gpt/evaluate.py --plugin my_tasks.py --tasks my_quiz --out results/quiz.json
  .venv/bin/python gpt/evaluate.py --list

--compare_base runs the same tasks on the base model too and prints the delta, the quickest way to check
whether fine-tuning helped the target task without hurting general ability (forgetting).
"""
import argparse
import datetime
import os

import torch

import evals
from evals.base import EvalContext
from lora import default_device, load_model

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None, help="base checkpoint (default: the adapter's base, else the newest)")
    p.add_argument("--adapter", default=None, help="LoRA/QLoRA adapter from finetune.py")
    p.add_argument("--quantize", default="keep", choices=["keep", "none", "nf4"],
                   help="base weights: keep the adapter's setting, full precision, or NF4 (QLoRA-style, less memory)")
    p.add_argument("--tasks", default="hellaswag", help="comma-separated task specs")
    p.add_argument("--limit", type=int, default=None, help="max examples per task")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    p.add_argument("--device", default=None)
    p.add_argument("--plugin", action="append", default=[], help=".py file that registers extra tasks")
    p.add_argument("--compare_base", action="store_true", help="also evaluate the base model and print deltas")
    p.add_argument("--out", default=None, help="write results JSON here")
    p.add_argument("--list", action="store_true", help="list registered tasks and exit")
    return p.parse_args(argv)


def make_context(args, device):
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": None,
             "auto": torch.bfloat16 if device.startswith("cuda") else None}[args.dtype]
    return EvalContext(device=device, limit=args.limit, batch_size=args.batch_size, dtype=dtype)


def main(argv=None):
    args = parse_args(argv)
    for path in args.plugin:
        evals.load_plugin(path)
    if args.list:
        for name, cls in sorted(evals.TASKS.items()):
            print(f"{name:12s} {(cls.__doc__ or '').strip().splitlines()[0] if cls.__doc__ else ''}")
        return
    specs = [s for s in args.tasks.split(",") if s]
    for s in specs:
        evals.build_task(s)   # fail fast on a typo before loading a 3.5GB checkpoint
    device = args.device or default_device()
    ctx = make_context(args, device)
    quantize = {"keep": "keep", "none": None, "nf4": "nf4"}[args.quantize]

    runs = {}
    if args.compare_base or not args.adapter:
        model, info = load_model(args.ckpt, device)
        print(f"base: {os.path.basename(info['ckpt'])} step {info['iter']} (val {info['best_val']})")
        runs["base"] = (evals.run_tasks(model, specs, ctx), info)
        base_ckpt = info["ckpt"]
        del model
    if args.adapter:
        model, info = load_model(args.ckpt or (base_ckpt if args.compare_base else None), device,
                                 adapter=args.adapter, quantize=quantize)
        print(f"adapter: {os.path.basename(args.adapter)} on {os.path.basename(info['ckpt'])}")
        runs["adapter"] = (evals.run_tasks(model, specs, ctx), info)

    if "base" in runs and "adapter" in runs:
        print("\n== adapter vs base")
        for spec in specs:
            b, a = runs["base"][0][spec], runs["adapter"][0][spec]
            deltas = [f"{k} {a[k]:.4f} ({a[k] - b[k]:+.4f})" for k in a
                      if isinstance(a[k], float) and k != "seconds"]
            print(f"  {spec}: " + " | ".join(deltas))

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        meta = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "device": device,
                "limit": args.limit, "tasks": specs,
                "models": {k: v[1] for k, v in runs.items()}}
        evals.write_results(args.out, {k: v[0] for k, v in runs.items()}, meta)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
