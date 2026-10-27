"""
Download TinyStories and tokenize it with GPT-2's BPE tokenizer (tiktoken) into flat binary files.
Run once:  .venv/bin/python gpt/prepare.py
Produces data/tinystories/train.bin and val.bin (uint16 token ids, stories separated by <|endoftext|>).
"""
import os
import urllib.request

import numpy as np
import tiktoken

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "tinystories")
RAW = os.path.join(ROOT, "raw")
BASE_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
FILES = {"train": "TinyStoriesV2-GPT4-train.txt", "val": "TinyStoriesV2-GPT4-valid.txt"}
SEPARATOR = "<|endoftext|>"
CHUNK_STORIES = 20000

enc = tiktoken.get_encoding("gpt2")
EOT = enc.eot_token  # 50256


def download(name):
    path = os.path.join(RAW, name)
    if os.path.exists(path):
        return path
    print(f"downloading {name} ...")
    def progress(blocks, block_size, total):
        done = blocks * block_size
        if total > 0 and blocks % 2000 == 0:
            print(f"  {done / 1e6:7.0f} / {total / 1e6:.0f} MB", flush=True)
    urllib.request.urlretrieve(BASE_URL + name, path + ".part", progress)
    os.rename(path + ".part", path)
    return path


def stories(path):
    """yield one story at a time without loading the whole file"""
    buf = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip() == SEPARATOR:
                story = "".join(buf).strip()
                if story:
                    yield story
                buf = []
            else:
                buf.append(line)
    story = "".join(buf).strip()
    if story:
        yield story


def tokenize(split, path):
    out_path = os.path.join(ROOT, f"{split}.bin")
    if os.path.exists(out_path):
        print(f"{out_path} already exists, skipping")
        return
    total = 0
    with open(out_path + ".part", "wb") as out:
        batch = []
        def flush():
            nonlocal total
            ids = enc.encode_ordinary_batch(batch, num_threads=8)
            flat = np.fromiter((t for doc in ids for t in (*doc, EOT)), dtype=np.uint16)
            flat.tofile(out)
            total += len(flat)
            print(f"  {split}: {total / 1e6:.1f}M tokens", flush=True)
        for story in stories(path):
            batch.append(story)
            if len(batch) == CHUNK_STORIES:
                flush()
                batch = []
        if batch:
            flush()
    os.rename(out_path + ".part", out_path)
    print(f"{split}: {total:,} tokens -> {out_path}")


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    for split, name in FILES.items():
        tokenize(split, download(name))
