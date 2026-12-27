"""Rolling checkpoint for the replicated FP32 trainable parameters. No frozen weights."""

import os
import random

import numpy as np
import torch

from settings import BATCH, N_STEPS


def atomic_save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    probe = torch.load(tmp, map_location="cpu", mmap=True, weights_only=False)
    if probe.keys() != value.keys() or probe.get("signature") != value.get("signature"):
        raise IOError("Invalid checkpoint read-back")
    for key in ("step", "update"):
        if probe.get(key) != value.get(key):
            raise IOError("Checkpoint cursor changed")
    del probe
    if path.name == "resume.pt" and path.exists():
        import shutil
        previous = path.with_name("previous.pt")
        backup = path.with_name("previous.pending")
        shutil.copyfile(path, backup)
        from training.tree4_labels import sha
        if sha(path) != sha(backup):
            raise IOError("Inconsistent previous checkpoint")
        os.replace(backup, previous)
    os.replace(tmp, path)


def rng_state():
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(),
        tracker=get_cuda_rng_tracker().get_states(),
    )


def restore_rng(value):
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

    random.setstate(value["python"])
    np.random.set_state(value["numpy"])
    torch.set_rng_state(value["torch"])
    torch.cuda.set_rng_state(value["cuda"])
    get_cuda_rng_tracker().set_states(value["tracker"])


def save(trainer, path, rng):
    step = trainer.state.iteration
    if trainer.state.consumed_train_samples != BATCH * step:
        raise ValueError("Optimizer and input cursors are out of sync")
    atomic_save(
        path,
        dict(
            step=step,
            signature=trainer.signature,
            rng=rng,
            task=trainer.task.state_dict(),
            optimizer=trainer.optimizer.state_dict(),
            scheduler=trainer.opt_param_scheduler.state_dict(),
        ),
    )


def restore(trainer, path, rank):
    # Own local training artifact only. Optimizer and RNG contain non-tensor Python values.
    # Do not mmap: rank 0 replaces the rolling checkpoint after all peers have loaded.
    state = torch.load(path, map_location="cpu", weights_only=False)
    step = state["step"]
    if state["signature"] != trainer.signature or not 0 < step <= N_STEPS:
        raise ValueError("Checkpoint requires the same data, backbone, schedule and optimizer")
    trainer.task.load_state_dict(state["task"], strict=True)
    trainer.optimizer.load_state_dict(state["optimizer"])
    trainer.opt_param_scheduler.load_state_dict(state["scheduler"])
    trainer.state.iteration = step
    trainer.state.consumed_train_samples = step * BATCH
    trainer.args.consumed_train_samples = step * BATCH
    return state["rng"][rank]
