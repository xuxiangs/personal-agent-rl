from __future__ import annotations

import os
from contextlib import nullcontext
from datetime import timedelta


class TrainingContext:
    def __init__(self, device_name):
        import torch
        import torch.distributed as dist

        self.rank = int(os.environ.get("RANK", "0"))
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.owns_group = False
        self.device = (
            torch.device(device_name, self.local_rank)
            if device_name == "cuda"
            else torch.device("cpu")
        )
        if device_name == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA GPU required by this configuration")
            torch.cuda.set_device(self.device)
        if self.world_size > 1:
            if not dist.is_initialized():
                dist.init_process_group(
                    backend="nccl" if device_name == "cuda" else "gloo",
                    timeout=timedelta(minutes=5),
                )
                self.owns_group = True
            if dist.get_world_size() != self.world_size or dist.get_rank() != self.rank:
                raise ValueError(
                    "Process group differs from torchrun rank configuration"
                )

    @property
    def primary(self):
        return self.rank == 0

    def barrier(self):
        if self.world_size > 1:
            import torch.distributed as dist

            dist.barrier()

    def reduce(self, values, maximum=False):
        import torch
        import torch.distributed as dist

        tensor = torch.as_tensor(values, dtype=torch.float64, device=self.device)
        if self.world_size > 1:
            dist.all_reduce(
                tensor, op=dist.ReduceOp.MAX if maximum else dist.ReduceOp.SUM
            )
        return tensor.tolist()

    def wrap(self, model):
        if self.world_size == 1:
            return model
        from torch.nn.parallel import DistributedDataParallel

        return DistributedDataParallel(
            model,
            device_ids=[self.local_rank] if self.device.type == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=False,
        )

    def sync_context(self, model, last_microbatch):
        return (
            nullcontext()
            if self.world_size == 1 or last_microbatch
            else model.no_sync()
        )

    def close(self):
        if self.owns_group:
            import torch.distributed as dist

            dist.destroy_process_group()


class ZeroLossPadding:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if index >= 0:
            return self.rows[index]
        return {**self.rows[~index], "zero_loss": True}


class RankBatchSampler:
    def __init__(self, global_sampler, rank, world_size):
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("Invalid sampler rank or world size")
        self.global_sampler, self.rank, self.world_size = (
            global_sampler,
            rank,
            world_size,
        )

    def __len__(self):
        return len(self.global_sampler)

    def __iter__(self):
        for batch in self.global_sampler:
            padding = (-len(batch)) % self.world_size
            full = batch + [~batch[i % len(batch)] for i in range(padding)]
            yield full[self.rank :: self.world_size]
