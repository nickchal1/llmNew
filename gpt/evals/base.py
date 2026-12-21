"""
Task base classes and the scoring primitives they share.

Three scoring styles cover most LM benchmarks:
  MultipleChoiceTask  pick the choice with the lowest loss given the context (HellaSwag, ARC, PIQA, MMLU-style)
  PerplexityTask      mean next-token loss / perplexity / bits-per-byte on held-out text
  GenerationTask      greedy-generate from a prompt and compare against a reference (exact match / contains)
A new benchmark usually only needs to implement examples().
"""
import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F


@dataclass
class EvalContext:
    device: str
    limit: int | None = None          # max examples per task (None = all)
    batch_size: int = 8
    dtype: torch.dtype | None = None  # autocast dtype (None = off)
    data_root: str = ""
    log: Callable = print
    enc: object = field(default_factory=lambda: tiktoken.get_encoding("gpt2"))

    def autocast(self):
        dev = self.device.split(":")[0]
        return torch.autocast(device_type=dev, dtype=self.dtype or torch.float32, enabled=self.dtype is not None)


class Task:
    task_name = "task"

    def run(self, model, ctx: EvalContext) -> dict:
        raise NotImplementedError

    def limited(self, items, ctx):
        for i, x in enumerate(items):
            if ctx.limit is not None and i >= ctx.limit:
                return
            yield x


# ---------------------------------------------------------------- scoring primitives

@torch.no_grad()
def all_logits(model, tokens, ctx):
    """(B, T, V) logits at every position. forward() only returns all positions when given targets;
    all -100 targets are ignored by the loss (which comes out NaN and is discarded)"""
    with ctx.autocast():
        logits, _ = model(tokens, torch.full_like(tokens, -100))
    return logits.float()


@torch.no_grad()
def score_continuations(model, context_ids, continuations, ctx):
    """
    For each continuation: summed NLL of its tokens given the context, its token count, and whether greedy
    decoding would reproduce it exactly (all its tokens are the argmax). Context is left-truncated to fit.
    """
    max_len = model.cfg.max_seq_len
    rows, spans = [], []
    for cont in continuations:
        ctx_ids = context_ids[-(max_len - len(cont)):] if len(context_ids) + len(cont) > max_len else context_ids
        rows.append(list(ctx_ids) + list(cont))
        spans.append((len(ctx_ids), len(ctx_ids) + len(cont)))
    T = max(len(r) for r in rows)
    pad = ctx.enc.eot_token   # right padding never affects earlier positions (causal)
    tokens = torch.full((len(rows), T), pad, dtype=torch.long)
    for i, r in enumerate(rows):
        tokens[i, :len(r)] = torch.tensor(r)
    tokens = tokens.to(ctx.device)
    logits = all_logits(model, tokens, ctx)
    out = []
    for i, (s, e) in enumerate(spans):
        pred = logits[i, s - 1:e - 1]          # logits at t predict token t+1
        tgt = tokens[i, s:e]
        nll = F.cross_entropy(pred, tgt, reduction="sum").item()
        out.append((nll, e - s, bool((pred.argmax(-1) == tgt).all())))
    return out


@torch.no_grad()
def greedy_generate(model, prompt_ids, max_new_tokens, ctx, stop_token=None):
    prompt_ids = prompt_ids[-(model.cfg.max_seq_len - max_new_tokens):]
    x = torch.tensor([prompt_ids], device=ctx.device)
    with ctx.autocast():
        out = model.generate(x, max_new_tokens, temperature=1.0, top_k=1, stop_token=stop_token)
    return out[0, len(prompt_ids):].tolist()


# ---------------------------------------------------------------- task styles

class MultipleChoiceTask(Task):
    """examples() yields {"context": str, "choices": [str, ...], "label": int}.
    Choices should carry their own leading space (" Paris"), like the text the model was trained on."""
    prepend_eot = True   # start each context like a fresh document, as in pretraining

    def examples(self):
        raise NotImplementedError

    def run(self, model, ctx):
        n = acc = acc_norm = 0
        for ex in self.limited(self.examples(), ctx):
            c = ([ctx.enc.eot_token] if self.prepend_eot else []) + ctx.enc.encode(ex["context"])
            scores = score_continuations(model, c, [ctx.enc.encode(ch) for ch in ex["choices"]], ctx)
            total = [s[0] for s in scores]
            norm = [s[0] / max(1, s[1]) for s in scores]
            acc += int(np.argmin(total) == ex["label"])
            acc_norm += int(np.argmin(norm) == ex["label"])
            n += 1
            if n % 1000 == 0:
                ctx.log(f"   {n:6d} | acc {acc / n:.4f} | acc_norm {acc_norm / n:.4f}")
        return {"n": n, "acc": acc / max(1, n), "acc_norm": acc_norm / max(1, n)}


class PerplexityTask(Task):
    """texts() yields strings; each is scored as its own document. Reports token loss, perplexity and
    bits per byte (tokenizer-independent, so comparable across vocabularies)."""

    def texts(self):
        raise NotImplementedError

    def run(self, model, ctx):
        nll = n_tok = n_bytes = n = 0
        T = model.cfg.max_seq_len
        for text in self.limited(self.texts(), ctx):
            ids = [ctx.enc.eot_token] + ctx.enc.encode_ordinary(text) + [ctx.enc.eot_token]
            for s in range(0, len(ids) - 1, T):          # long texts: consecutive windows
                chunk = torch.tensor([ids[s:s + T + 1]], device=ctx.device)
                with ctx.autocast():
                    logits, _ = model(chunk[:, :-1], torch.full_like(chunk[:, :-1], -100))
                nll += F.cross_entropy(logits[0].float(), chunk[0, 1:], reduction="sum").item()
                n_tok += chunk.shape[1] - 1
            n_bytes += len(text.encode("utf-8"))
            n += 1
        loss = nll / max(1, n_tok)
        return {"n": n, "tokens": n_tok, "loss": loss, "ppl": math.exp(min(loss, 50)),
                "bpb": nll / math.log(2) / max(1, n_bytes)}


class GenerationTask(Task):
    """examples() yields {"prompt": str, "answer": str or [str, ...]}. Greedy decoding; reports exact match
    (normalized whitespace/case) and 'contains' (any reference appears in the output)."""
    max_new_tokens = 32
    stop_on_newline = True

    def examples(self):
        raise NotImplementedError

    @staticmethod
    def normalize(s):
        return " ".join(s.lower().strip().split()).strip(".")

    def run(self, model, ctx):
        n = em = contains = 0
        for ex in self.limited(self.examples(), ctx):
            ids = [ctx.enc.eot_token] + ctx.enc.encode(ex["prompt"])
            out = ctx.enc.decode(greedy_generate(model, ids, self.max_new_tokens, ctx, ctx.enc.eot_token))
            out = out.split("<|endoftext|>")[0]
            if self.stop_on_newline:
                out = out.strip("\n").split("\n")[0]
            refs = ex["answer"] if isinstance(ex["answer"], list) else [ex["answer"]]
            em += int(any(self.normalize(out) == self.normalize(r) for r in refs))
            contains += int(any(self.normalize(r) in self.normalize(out) for r in refs))
            n += 1
        return {"n": n, "exact_match": em / max(1, n), "contains": contains / max(1, n)}
