"""
Built-in tasks.

  hellaswag            commonsense sentence completion, 4-way MC (10,042 val examples). GPT-2 124M ~0.295 acc_norm
  lambada              predict the last word of a passage (5,153 examples): greedy accuracy + last-word perplexity
  val_loss[:dataset]   next-token loss on a tokenized val.bin (default fineweb), deterministic windows
  mc:<file.jsonl>      your own multiple choice: {"context", "choices", "label"}
  ppl:<file.jsonl|txt> your own perplexity set: {"text"} per line, or a plain text file (one document)
  gen:<file.jsonl>     your own generation set: {"prompt", "answer"} (answer may be a list)
"""
import json
import math
import os
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

from . import register
from .base import GenerationTask, MultipleChoiceTask, PerplexityTask, Task, score_continuations

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data")


def download(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return path


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


@register("hellaswag")
class HellaSwag(MultipleChoiceTask):
    URL = "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_val.jsonl"

    def examples(self):
        path = download(self.URL, os.path.join(DATA, "hellaswag", "hellaswag_val.jsonl"))
        for ex in read_jsonl(path):
            yield {"context": ex["ctx"], "choices": [" " + e for e in ex["endings"]], "label": ex["label"]}


@register("lambada")
class Lambada(Task):
    """OpenAI's LAMBADA test split (the version GPT-2 reported on)"""
    URL = "https://openaipublic.blob.core.windows.net/gpt-2/data/lambada_test.jsonl"

    def run(self, model, ctx):
        path = download(self.URL, os.path.join(DATA, "lambada", "lambada_test.jsonl"))
        n = correct = nll = n_tok = 0
        for ex in self.limited(read_jsonl(path), ctx):
            text = ex["text"].strip()
            context, word = text.rsplit(" ", 1)
            c = [ctx.enc.eot_token] + ctx.enc.encode(context)
            (s, k, greedy), = score_continuations(model, c, [ctx.enc.encode(" " + word)], ctx)
            correct += int(greedy)
            nll += s
            n_tok += k
            n += 1
        return {"n": n, "acc": correct / max(1, n), "ppl": math.exp(nll / max(1, n_tok))}


@register("val_loss")
class ValLoss(Task):
    """loss on the first windows of data/<dataset>/val.bin; --limit = number of windows (default 200)"""
    def __init__(self, dataset="fineweb"):
        self.dataset = dataset

    @torch.no_grad()
    def run(self, model, ctx):
        path = os.path.join(ctx.data_root or DATA, self.dataset, "val.bin")
        data = np.memmap(path, dtype=np.uint16, mode="r")
        T = model.cfg.max_seq_len
        n_windows = min(ctx.limit or 200, (len(data) - 1) // T)
        total, count = 0.0, 0
        for s in range(0, n_windows, ctx.batch_size):
            idx = range(s, min(n_windows, s + ctx.batch_size))
            x = torch.from_numpy(np.stack([data[i * T:(i + 1) * T] for i in idx]).astype(np.int64)).to(ctx.device)
            y = torch.from_numpy(np.stack([data[i * T + 1:(i + 1) * T + 1] for i in idx]).astype(np.int64)).to(ctx.device)
            with ctx.autocast():
                logits, _ = model(x, y)
            total += F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="sum").item()
            count += y.numel()
        loss = total / count
        return {"windows": n_windows, "tokens": count, "loss": loss, "ppl": math.exp(loss)}


@register("mc")
class JsonlMC(MultipleChoiceTask):
    def __init__(self, path):
        self.path = path

    def examples(self):
        for ex in read_jsonl(self.path):
            yield {"context": ex["context"], "choices": ex["choices"], "label": int(ex["label"])}


@register("ppl")
class JsonlPPL(PerplexityTask):
    def __init__(self, path):
        self.path = path

    def texts(self):
        if self.path.endswith(".jsonl"):
            for ex in read_jsonl(self.path):
                yield ex["text"]
        else:
            with open(self.path, encoding="utf-8") as f:
                yield f.read()


@register("gen")
class JsonlGen(GenerationTask):
    def __init__(self, path):
        self.path = path

    def examples(self):
        yield from read_jsonl(self.path)
