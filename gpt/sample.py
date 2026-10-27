"""
Generate text from the trained checkpoint.
Run:  .venv/bin/python gpt/sample.py --prompt "Once upon a time"
      .venv/bin/python gpt/sample.py --prompt "The dragon" --temperature 0.7 --top_k 40 --num 3
      .venv/bin/python gpt/sample.py --benchmark     # KV cache vs no cache speed
Uses the most recently written checkpoint in checkpoints/ unless --ckpt is given.
"""
import argparse
import glob
import os
import time

import tiktoken
import torch

from model import GPT, GPTConfig

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", default="Once upon a time")
    p.add_argument("--max_new_tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--num", type=int, default=1, help="how many samples")
    p.add_argument("--no_cache", action="store_true")
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--ckpt", default=None)
    args = p.parse_args()
    if args.ckpt is None:
        found = glob.glob(os.path.join(HERE, "..", "checkpoints", "*.pt"))
        if not found:
            raise SystemExit("no checkpoint in checkpoints/; pass --ckpt")
        args.ckpt = max(found, key=os.path.getmtime)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"loaded checkpoint from step {ckpt['iter']} (val loss {ckpt['best_val']:.3f})\n")

    enc = tiktoken.get_encoding("gpt2")
    prompt = torch.tensor([enc.encode(args.prompt)], device=device)

    if args.benchmark:
        for use_cache in (False, True):
            torch.manual_seed(0)
            model.generate(prompt, 5, use_cache=use_cache)  # warm-up
            if device == "mps":
                torch.mps.synchronize()
            t = time.time()
            out = model.generate(prompt, args.max_new_tokens, top_k=args.top_k, use_cache=use_cache)
            if device == "mps":
                torch.mps.synchronize()
            n = out.shape[1] - prompt.shape[1]
            print(f"{'with' if use_cache else 'without'} KV cache: {n / (time.time() - t):6.1f} tokens/s")
        return

    for i in range(args.num):
        out = model.generate(prompt, args.max_new_tokens, args.temperature, args.top_k,
                             use_cache=not args.no_cache, stop_token=enc.eot_token)
        text = enc.decode([t for t in out[0].tolist() if t != enc.eot_token])
        print(text)
        if i < args.num - 1:
            print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    main()
