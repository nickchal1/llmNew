"""
HellaSwag eval: for each context, pick which of 4 endings the model finds most likely.
Run:  .venv/bin/python gpt/hellaswag.py                # full val set (10,042 examples)
      .venv/bin/python gpt/hellaswag.py --limit 200    # quick check
Downloads hellaswag_val.jsonl into data/hellaswag/ on first use.
Uses the most recently written checkpoint in checkpoints/ unless --ckpt is given.
Reference points: random 25%, GPT-2 124M ~29.5% acc_norm.
"""
import argparse
import glob
import json
import os
import urllib.request

import tiktoken
import torch
import torch.nn.functional as F

from model import GPT, GPTConfig

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data", "hellaswag")
URL = "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_val.jsonl"


def load_examples(limit=None):
    path = os.path.join(DATA_DIR, "hellaswag_val.jsonl")
    if not os.path.exists(path):
        os.makedirs(DATA_DIR, exist_ok=True)
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, path)
    with open(path, encoding="utf-8") as f:
        examples = [json.loads(line) for line in f]
    return examples[:limit] if limit else examples


def render(example, enc, device):
    """(4, T) tokens, one row per ending, and a (4, T) mask that is 1 on the ending tokens"""
    ctx = [enc.eot_token] + enc.encode(example["ctx"])   # eot first: same "start of document" as training
    rows = [ctx + enc.encode(" " + ending) for ending in example["endings"]]
    T = max(len(r) for r in rows)
    tokens = torch.full((4, T), enc.eot_token, dtype=torch.long)   # right padding never affects earlier positions
    mask = torch.zeros(4, T)
    for i, row in enumerate(rows):
        tokens[i, :len(row)] = torch.tensor(row)
        mask[i, len(ctx):len(row)] = 1
    return tokens.to(device), mask.to(device)


@torch.no_grad()
def evaluate(model, device, limit=None, log=print):
    """returns (acc, acc_norm): acc picks the lowest summed ending loss, acc_norm the lowest mean"""
    was_training = model.training
    model.eval()
    enc = tiktoken.get_encoding("gpt2")
    n = correct = correct_norm = 0
    for ex in load_examples(limit):
        tokens, mask = render(ex, enc, device)
        # forward only returns logits at every position when given targets; all -100 means its loss is ignored
        logits, _ = model(tokens, torch.full_like(tokens, -100))
        # logits at position t predict token t+1
        losses = F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), tokens[:, 1:].flatten(),
                                 reduction="none").view(4, -1)
        m = mask[:, 1:]
        total = (losses * m).sum(dim=1)
        n += 1
        correct += int(total.argmin().item() == ex["label"])
        correct_norm += int((total / m.sum(dim=1)).argmin().item() == ex["label"])
        if n % 1000 == 0:
            log(f"{n:6d} | acc {correct / n:.4f} | acc_norm {correct_norm / n:.4f}")
    model.train(was_training)
    return correct / n, correct_norm / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=None, help="only the first N examples")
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
    print(f"loaded {os.path.basename(args.ckpt)} from step {ckpt['iter']} (val loss {ckpt['best_val']:.3f})\n")

    acc, acc_norm = evaluate(model, device, args.limit)
    print(f"\nHellaSwag: acc {acc:.4f} | acc_norm {acc_norm:.4f}")


if __name__ == "__main__":
    main()
