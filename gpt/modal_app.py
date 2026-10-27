"""
Run data prep and training on Modal.

One-time setup (on your Mac):
    .venv/bin/pip install modal
    .venv/bin/modal setup

1. Prepare FineWeb-Edu (CPU container, ~1 hour, writes ~20GB to the volume):
    .venv/bin/modal run gpt/modal_app.py::prepare

2. Train (--detach keeps it running if you close the terminal):
    .venv/bin/modal run --detach gpt/modal_app.py::launch                              # 1x B200
    .venv/bin/modal run --detach gpt/modal_app.py::launch --gpus 8                     # 8x B200
    .venv/bin/modal run --detach gpt/modal_app.py::launch --args "--max_iters 200"     # short test run
    (always resumes from the last checkpoint for the same --model/--data, so a stopped or preempted run continues)

3. Download the checkpoint, then sample locally:
    .venv/bin/modal volume get mla-gpt checkpoints/ckpt_125m_fineweb.pt checkpoints/
    .venv/bin/python gpt/sample.py --prompt "The ocean is"
"""
import os
import shlex
import subprocess
import sys
import threading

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


# can be preempted, which restarts prep from scratch; add nonpreemptible=True to prevent that (3x CPU/memory price)
@app.function(image=image, volumes={VOL_PATH: volume}, cpu=32, memory=64 * 1024, timeout=6 * 3600)
def prepare():
    subprocess.run([sys.executable, "/root/gpt/prepare_fineweb.py", f"{VOL_PATH}/data/fineweb"], check=True)
    volume.commit()


GPU_TYPES = ["B200", "H200", "H100"]   # first one available wins; train.py shrinks the micro-batch on 80GB GPUs
TRAIN_OPTS = dict(image=image, volumes={VOL_PATH: volume}, cpu=16, memory=128 * 1024, timeout=24 * 3600)


def gpus(n):
    return [f"{g}:{n}" if n > 1 else g for g in GPU_TYPES]


def run_training(args):
    """trains on every GPU the container has"""
    import torch

    # always --resume: if Modal preempts the GPU and restarts this function, it continues from the last
    # checkpoint instead of starting over and overwriting it. For a fresh run, delete the old checkpoint
    # (modal volume rm mla-gpt checkpoints/<file>) or pass a different --model / --data.
    argv = ["--data_root", f"{VOL_PATH}/data", "--out_dir", f"{VOL_PATH}/checkpoints", "--resume"]
    argv += [a for a in shlex.split(args) if a != "--resume"]

    n_gpus = torch.cuda.device_count()
    print(f"running on {n_gpus}x {torch.cuda.get_device_name(0)}")
    if n_gpus <= 1:
        sys.path.insert(0, "/root/gpt")
        import train as train_script
        train_script.main(argv, on_checkpoint=volume.commit)
    else:
        # one process per GPU; the volume is synced from here every few minutes so checkpoints persist
        proc = subprocess.Popen(["torchrun", "--standalone", f"--nproc_per_node={n_gpus}",
                                 "/root/gpt/train.py", *argv])
        stop = threading.Event()
        def sync():
            while not stop.wait(300):
                volume.commit()
        threading.Thread(target=sync, daemon=True).start()
        code = proc.wait()
        stop.set()
        volume.commit()
        if code != 0:
            raise RuntimeError(f"torchrun exited with code {code}")
    volume.commit()


# one function per GPU count, since a GPU fallback list can only be set in the decorator
@app.function(gpu=gpus(1), **TRAIN_OPTS)
def train(args: str = ""):
    run_training(args)


@app.function(gpu=gpus(2), **TRAIN_OPTS)
def train_x2(args: str = ""):
    run_training(args)


@app.function(gpu=gpus(4), **TRAIN_OPTS)
def train_x4(args: str = ""):
    run_training(args)


@app.function(gpu=gpus(8), **TRAIN_OPTS)
def train_x8(args: str = ""):
    run_training(args)


@app.local_entrypoint()
def launch(args: str = "", gpus: int = 1):
    """picks the function for the requested GPU count, then runs it remotely"""
    fns = {1: train, 2: train_x2, 4: train_x4, 8: train_x8}
    if gpus not in fns:
        raise SystemExit(f"--gpus must be one of {sorted(fns)}")
    fns[gpus].remote(args)
