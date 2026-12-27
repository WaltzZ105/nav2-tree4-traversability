"""Integrate the NAV2 navigation and traversal losses into the upstream Megatron SFT loop."""

import itertools
import subprocess
import sys
import time
from settings import HERE, OUTPUT, SMOKE
from training.resume import atomic_save, rng_state, save
import json
import os
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from megatron.core import parallel_state as mpu
from swift.megatron.trainers import MegatronTrainer

from training.megatron.adapter import checkpoint, install
from training.tree4_batch import Scheduled, TargetCollator, verify_update
from training.tree4_head import loss_sums


class Nav2MegatronTrainer(MegatronTrainer):
    allowed_micro = (8,)
    last_saved = 0

    def __init__(self, args, template):
        if (
            args.packing
            or not args.padding_free
            or args.train_dataloader_shuffle
            or args.pipeline_model_parallel_size != 1
            or args.context_parallel_size != 1
            or args.calculate_per_token_loss
            or args.task_type != "causal_lm"
            or args.tuner_type != "full"
        ):
            raise ValueError("Use padding_free, no dataset packing or shuffle, PP=CP=1")
        if (
            not args.no_save_optim
            or not args.no_save_rng
            or not args.save_safetensors
            or args.mcore_model
            or args.mcore_adapter
        ):
            raise ValueError("Use the released Stage-1 weights-only checkpoint configuration")
        shape = (
            args.micro_batch_size,
            mpu.get_data_parallel_world_size(),
            args.num_microbatches,
            args.global_batch_size,
        )
        micro, dp, accum, total = shape
        if (
            micro not in self.allowed_micro
            or dp != 4
            or micro * dp * accum != total
            or total != 320
            or args.train_iters != 9039
        ):
            raise ValueError(f"Unapproved batch or schedule {shape} / {args.train_iters}")
        if dist.get_rank() == 0:
            print("Tree4 per-rank x DP x accumulation = global", shape, flush=True)
        self.verify_update = os.getenv("NAV2_VERIFY_UPDATE") == "1"
        self.before = None
        super().__init__(args, template)

    def _prepare_peft_model(self, models):
        self.bridge.load_weights(models, self.args.model_dir)
        if len(models) != 1:
            raise ValueError("The NAV2 adapter expects one model chunk per rank")
        model = models[0]
        model.requires_grad_(False)
        self.task = install(model)
        return models

    def _get_data_collator(self):
        return TargetCollator(super()._get_data_collator(), Path(os.environ["TREE4_ROOT"]))

    def _prepare_dataloader(self, train_dataset, val_dataset=None):
        if val_dataset is not None or not self.args.padding_free:
            raise ValueError("Use the standalone closed-loop evaluator and a padding-free train set")
        scheduled = Scheduled(train_dataset, Path(os.environ["TREE4_ORDER"]))
        self.nav2_schedule = scheduled.indices
        if SMOKE:
            scheduled.indices = scheduled.indices[: 3 * self.args.global_batch_size]
        return super()._prepare_dataloader(scheduled)

    def train_step(self, train_data_iterator):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        batches = list(itertools.islice(train_data_iterator, self.args.num_microbatches))
        if len(batches) != self.args.num_microbatches:
            raise ValueError("Incomplete Megatron optimizer batch")
        if any(batch["nav2_targets"]["real"].numel() != self.args.micro_batch_size for batch in batches):
            raise ValueError("Unexpected microbatch size")
        ys = [batch["nav2_targets"] for batch in batches]
        local = torch.cat([torch.stack([y["slot"], y["src"], y["null"].long()], dim=1) for y in ys])
        local = local.to("cuda")
        group = mpu.get_data_parallel_group()
        received = [torch.empty_like(local) for _ in range(4)]
        dist.all_gather(received, local, group=group)
        verify_update(self.nav2_schedule, self.state.iteration, torch.cat(received).cpu())
        counts = [sum(int((y["real"] & ~y["null"]).sum()) for y in ys),
                  sum(int(y["trav_mask"].any(1).sum()) for y in ys),
                  sum(int(y["mask"].sum()) for y in ys)]
        self.denominators = torch.tensor(counts, dtype=torch.float32, device="cuda")
        dist.all_reduce(self.denominators, group=group)
        expected = [137, 15] if self.state.iteration == 9038 else [288, 32]
        if self.denominators[:2].tolist() != expected or self.denominators[2].item() < 1:
            raise ValueError("Invalid global navigation, traversability or action counts")
        if self.verify_update and self.before is None:
            self.before = {name: weight.detach().clone() for name, weight in self.tracked().items()}
        self.step_parts = torch.zeros(3, device="cuda", dtype=torch.float32)
        result = super().train_step(iter(batches))
        dist.all_reduce(self.step_parts, group=group)
        if not torch.isfinite(self.step_parts).all():
            raise FloatingPointError("Non-finite NAV2 loss")
        if self.before is not None:
            updates = {
                name: float((weight.detach() - self.before[name]).norm())
                for name, weight in self.tracked().items()
            }
            if all(delta > 0 for delta in updates.values()):
                if dist.get_rank() == 0:
                    print(json.dumps({"head_and_adapter_updates": updates}), flush=True)
                self.verify_update = False
                self.before = None
            elif self.state.iteration - self.initial_step + 1 >= 3:
                raise ValueError(f"NAV2 parameters did not update in the first three steps: {updates}")
        if not result[2] or not torch.isfinite(torch.as_tensor(result[1])).all():
            raise FloatingPointError("Invalid optimizer step")
        torch.cuda.synchronize()
        stats = torch.tensor(
            [time.perf_counter() - start, torch.cuda.max_memory_reserved() / 2**30], device="cuda"
        )
        dist.all_reduce(stats, op=dist.ReduceOp.MAX)
        if dist.get_rank() == 0:
            metrics = dict(
                step=self.state.iteration + 1,
                seconds=stats[0].item(), loss=self.step_parts.sum().item(),
                weighted_nav=self.step_parts[0].item(), weighted_trav=self.step_parts[1].item(),
                action_loss=self.step_parts[2].item(), grad_norm=float(result[1]),
                lr=float(self.optimizer.param_groups[0]["lr"]),
                peak_reserved_gib=stats[1].item(),
                real=sum(expected), nav=expected[0], trav=expected[1], action_cells=int(self.denominators[2]),
                micro=self.args.micro_batch_size,
                dp=4,
                accumulation=len(batches),
                global_batch=4 * len(batches) * self.args.micro_batch_size,
            )
            print("TREE4 STEP", json.dumps(metrics), flush=True)
        return result

    def tracked(self):
        return {
            "heatmap_head": self.task.head.hm_head.weight,
            "action_head": self.task.head.ac_head.weight,
            "input_projection": self.task.input_projection.weight,
            "lora_B": self.task.adapters[0].lora_B,
        }

    def forward_step(self, data_iterator, model):
        batch = self.get_batch(data_iterator)
        targets = batch.pop("nav2_targets")
        batch.pop("loss_scale", None)
        batch.pop("labels")
        return model(**batch), partial(self.nav2_loss, targets=targets)

    def nav2_loss(self, output, *, targets):
        heatmap = output[..., 0].float()
        actions = output[..., 1:].reshape(*heatmap.shape, 4, 4).float()
        numerators = loss_sums((heatmap, actions), targets)
        contributions = numerators / self.denominators * numerators.new_tensor([.9, .1, 1.])
        self.step_parts.add_(contributions.detach())
        scale = self.args.num_microbatches * mpu.get_data_parallel_world_size()
        total = scale * contributions.sum()
        metrics = scale * contributions.detach()
        return total, {
            "loss": torch.stack([total.detach(), torch.ones_like(total)]),
            "heatmap_loss": torch.stack([metrics[0], torch.ones_like(total)]),
            "traversability_loss": torch.stack([metrics[1], torch.ones_like(total)]),
            "action_loss": torch.stack([metrics[2], torch.ones_like(total)]),
        }

    def _log_callback(self, logs, n_steps):
        for component in ("heatmap_loss", "traversability_loss", "action_loss"):
            if component in logs:
                dist.all_reduce(logs[component], group=mpu.get_data_parallel_group())
        return super()._log_callback(logs, n_steps)

    def save_checkpoint(self):
        step = self.state.iteration
        output = OUTPUT / f"checkpoint-{step}"
        self.state.last_model_checkpoint = str(output)
        states = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(states, rng_state())
        nav2 = checkpoint(self.task, step)
        if dist.get_rank() == 0:
            nav2["signature"] = self.signature
            atomic_save(output / "nav2.pt", nav2)
            save(self, OUTPUT / "resume.pt", states)
            print("TREE4 SAVED", step, flush=True)
        dist.barrier()
        self.last_saved = step
        if os.environ["NAV2_EVAL"] == "1":
            torch.cuda.empty_cache()
            dist.barrier()
            if dist.get_rank() == 0:
                command = [sys.executable, str(HERE / "evaluate.py"), str(output / "nav2.pt")]
                if SMOKE:
                    command += ["--limit", "4"]
                subprocess.run(command, check=True)
            dist.barrier()
