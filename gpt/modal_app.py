"""
Run data prep and training on Modal.

One-time setup (on your Mac):
    .venv/bin/pip install modal
    .venv/bin/modal setup

1. Prepare FineWeb-Edu (CPU container, ~1 hour, writes ~20GB to the volume):
    .venv/bin/modal run gpt/modal_app.py::prepare

2. Train on a B200 (--detach keeps it running if you close the terminal):
    .venv/bin/modal run --detach gpt/modal_app.py::train
    .venv/bin/modal run --detach gpt/modal_app.py::train --args "--max_iters 2000"   # short test run
    .venv/bin/modal run --detach gpt/modal_app.py::train --args "--resume"           # continue after a stop

3. Download the checkpoint, then sample locally:
    .venv/bin/modal volume get mla-gpt checkpoints/ckpt_125m_fineweb.pt checkpoints/
    .venv/bin/python gpt/sample.py --prompt "The ocean is"
"""
import os
import shlex
import subprocess
import sys

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
VOL_PATH = "/vol"

app = modal.App("mla-gpt")
volume = modal.Volume.from_name("mla-gpt", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.14.1", "torchao==0.18.0", "numpy", "tiktoken", "datasets")
    .env({"HF_HOME": f"{VOL_PATH}/hf_cache"})   # keep the raw download on the volume so a retry doesn't refetch it
    .add_local_dir(HERE, "/root/gpt", ignore=["__pycache__"])
)


@app.function(image=image, volumes={VOL_PATH: volume}, cpu=32, memory=64 * 1024, timeout=6 * 3600)
def prepare():
    subprocess.run([sys.executable, "/root/gpt/prepare_fineweb.py", f"{VOL_PATH}/data/fineweb"], check=True)
    volume.commit()


@app.function(image=image, volumes={VOL_PATH: volume}, gpu="B200", cpu=16, memory=128 * 1024,
              timeout=24 * 3600)
def train(args: str = ""):
    sys.path.insert(0, "/root/gpt")
    import train as train_script

    argv = ["--data_root", f"{VOL_PATH}/data", "--out_dir", f"{VOL_PATH}/checkpoints"] + shlex.split(args)
    train_script.main(argv, on_checkpoint=volume.commit)
    volume.commit()
