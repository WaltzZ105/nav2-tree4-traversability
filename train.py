"""SimpleVLN Stage 1 input convention and Megatron SFT with the Tree4 navigation loss."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from settings import OUTPUT, SMOKE, N_STEPS, ORDER, TREE
from visual_tokens import CachedRows, install_reader
from feature_store import Store, identity
from training.traversal import DIGEST, VERSION
from training.resume import restore, restore_rng

rank = int(os.environ["LOCAL_RANK"])
if int(os.environ["WORLD_SIZE"]) != 4 or int(os.environ["RANK"]) != rank:
    raise ValueError("Use a single node with exactly four GPUs")
torch.cuda.set_device(rank)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
os.environ.update(TREE4_ROOT=str(TREE), TREE4_ORDER=str(ORDER))

from swift.megatron.pipelines.train.sft import MegatronSft
from swift.megatron.trainers import base as trainer_base
from training.megatron.nav2_megatron_trainer import Nav2MegatronTrainer


class Experiment(MegatronSft):
    def run(self):
        args = self.args
        key = identity(os.environ["NAV2_BASE_HASH"])
        dataset = CachedRows(self.template, Store())
        args.init_iters(dataset, None)
        if args.use_distributed_optimizer or args.overlap_param_gather:
            raise ValueError("A replicated optimizer is required for portable resume")
        # The synthetic JIT allocation uses the maximum length for every row.
        # Limit only that random warmup tensor, never a real sequence.
        warm = trainer_base.warmup_jit_function

        def warmup(config, args):
            return warm(
                config,
                SimpleNamespace(
                    seq_length=min(4096, args.seq_length),
                    micro_batch_size=args.micro_batch_size,
                    bf16=args.bf16,
                    fp16=args.fp16,
                ),
            )

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with patch.object(trainer_base, "warmup_jit_function", warmup):
            trainer = Nav2MegatronTrainer(args, self.template)
        trainer.signature = dict(
            **key,
            traversal=VERSION, delta_sha=DIGEST,
            micro=args.micro_batch_size,
            dp=4,
            steps=N_STEPS,
            optimizer="replicated-adamw-v1",
            recompute_layers=args.recompute_num_layers,
            smoke=SMOKE
        )
        (vision,) = [
            m for m in trainer.unwrapped_models[0].modules() if type(m).__name__ == "Qwen3_5VisionModel"
        ]
        if any(p.requires_grad for p in vision.parameters()):
            raise ValueError("Cached histories require a frozen vision encoder")
        install_reader(vision)
        state = trainer.state
        restart = os.environ.get("NAV2_RESUME") == "1"
        rng = restore(trainer, OUTPUT / "resume.pt", rank) if restart else None
        trainer.initial_step = state.iteration
        stop = int(os.environ.get("NAV2_SMOKE_STEPS", "3")) if SMOKE else N_STEPS
        if not state.iteration < stop <= (3 if SMOKE else N_STEPS):
            raise ValueError("Already finished or invalid smoke step")
        dist.barrier()
        if rank == 0:
            print(
                "TREE4 START",
                trainer.signature,
                "step",
                state.iteration,
                "cursor",
                state.consumed_train_samples,
                "until",
                stop,
                flush=True,
            )
        train_it, val_it = trainer.setup_training(dataset, None)
        if rng is not None:
            restore_rng(rng)
        while state.iteration < stop:
            trainer.run_train_step(train_it, val_it)
        if trainer.last_saved != stop:
            raise RuntimeError("Missing final checkpoint")
        trainer.finalize_training()
        if rank == 0:
            print("TREE4 FINISHED", stop, "cursor", state.consumed_train_samples, flush=True)


if __name__ == "__main__":
    from job import name_job
    name_job()
    # A failed rank must report its original error immediately. Collective
    # teardown can hang if its peers are still inside a gradient all-reduce.
    Experiment().main()
    if dist.is_initialized():
        dist.destroy_process_group()
