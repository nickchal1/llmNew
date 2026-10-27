"""
Download FineWeb-Edu (sample-10BT, ~10B tokens) and tokenize it with GPT-2's BPE into flat binary files.
Run once on the training machine:  python gpt/prepare_fineweb.py [output_dir]
On Modal:                          modal run gpt/modal_app.py::prepare
Needs ~30GB for the Hugging Face download cache plus ~20GB for the output.
Produces data/fineweb/train.bin and val.bin (uint16 token ids, documents separated by <|endoftext|>).
"""
import multiprocessing as mp
import os
import sys

import numpy as np
import tiktoken
from datasets import load_dataset

# optional first argument: output folder (Modal passes its volume path)
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "fineweb")
VAL_DOCS = 20000           # first documents go to validation (~20M tokens)
BUFFER_TOKENS = 100_000_000

enc = tiktoken.get_encoding("gpt2")
EOT = enc.eot_token


def tokenize(doc):
    ids = enc.encode_ordinary(doc["text"])
    ids.append(EOT)
    return np.array(ids, dtype=np.uint16)


def main():
    os.makedirs(ROOT, exist_ok=True)
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", num_proc=8)
    print(f"{len(ds):,} documents")

    files = {s: open(os.path.join(ROOT, f"{s}.bin.part"), "wb") for s in ("train", "val")}
    counts = {"train": 0, "val": 0}
    buf, buf_len = [], 0

    def flush(split):
        nonlocal buf, buf_len
        if buf:
            np.concatenate(buf).tofile(files[split])
        buf, buf_len = [], 0

    with mp.Pool(max(1, os.cpu_count() - 2)) as pool:
        for i, ids in enumerate(pool.imap(tokenize, ds, chunksize=64)):
            split = "val" if i < VAL_DOCS else "train"
            if i == VAL_DOCS:
                flush("val")
            buf.append(ids)
            buf_len += len(ids)
            counts[split] += len(ids)
            if buf_len >= BUFFER_TOKENS:
                flush(split)
                print(f"  {counts['train'] / 1e9:.2f}B train tokens", flush=True)
        flush("train" if len(ds) > VAL_DOCS else "val")

    for split, f in files.items():
        f.close()
        os.rename(os.path.join(ROOT, f"{split}.bin.part"), os.path.join(ROOT, f"{split}.bin"))
        print(f"{split}: {counts[split]:,} tokens")


if __name__ == "__main__":
    main()
