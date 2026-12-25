# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""torchtitan's own train step, run by its own `torchtitan.train.Trainer`: the job config an
experiment declares (`build_job_config`), its parallelism on torchtitan's fake backend
(`initialize_distributed`), the trainer built with fakes at its seams (`build_trainer`) and its
`train_step` called (`run_train_steps`)."""

from __future__ import annotations

import dataclasses
import gc
import os
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import torch
from torchtitan import train
from torchtitan.config import JobConfig

from .options import parse_model_name_and_flavor

# A step at which torchtitan's metrics processor logs nothing (`should_log`): a log reads the
# loss's value, which a recorded step does not hold.
_UNLOGGED_STEP = 2


def build_job_config(model: str, options: dict, step_sequence_count: int) -> JobConfig:
    """torchtitan's `JobConfig` with the experiment's `model` (`<name>/<flavor>`), each of
    `options` (`TORCHTITAN_OPTIONS`: `<section>.<field>`), a global batch of
    `step_sequence_count` sequences and the fake backend set; an unset option keeps torchtitan's
    default."""
    job = JobConfig()
    job.model.name, job.model.flavor = parse_model_name_and_flavor(model)
    for name, value in options.items():
        section, field = name.split(".")
        setattr(getattr(job, section), field, value)
    job.training.global_batch_size = step_sequence_count
    job.comm.mode = "fake_backend"
    job.metrics.log_freq = _UNLOGGED_STEP + 1
    return job


@contextmanager
def initialize_distributed(job: JobConfig, world_size: int):
    """torchtitan's parallelism of `job` over `world_size` ranks, by its own
    `Trainer.init_distributed` on its fake backend as rank 0, with the device mesh built; the
    process group is destroyed at the end. A recording inside it takes this group. Raises
    `ValueError` for a parallelism that torchtitan refuses."""
    with mock.patch.dict(os.environ, {"NGPU": str(world_size)}):
        try:
            dims = train.Trainer.init_distributed(SimpleNamespace(job_config=job))
            _ = dims.world_mesh
        except AssertionError as error:
            torch.distributed.destroy_process_group()
            raise ValueError(f"torchtitan refuses training.options: {error}") from error
    try:
        yield dims
    finally:
        torch.distributed.destroy_process_group()


@contextmanager
def build_trainer(job: JobConfig, dims):
    """torchtitan's `Trainer` of `job` on the parallelism `dims` (`initialize_distributed`),
    closed at the end. Its seams take fakes: no tokenizer and no dataset (`run_train_steps` gives
    the batches), and weights that keep no values. Call it inside a recording. Raises
    `ValueError` for a flavor the model does not name, and for a batch that torchtitan refuses."""
    spec = train.train_spec_module.get_train_spec(job.model.name)
    if job.model.flavor not in spec.model_args:
        raise ValueError(
            f"model {job.model.name}/{job.model.flavor}: torchtitan's {job.model.name} has the "
            f"flavors {sorted(spec.model_args)}"
        )
    spec = dataclasses.replace(spec, build_tokenizer_fn=None, build_dataloader_fn=lambda **_: ())
    was_gc_enabled = gc.isenabled()
    trainer = None
    with (
        mock.patch.dict(os.environ, {"LOCAL_RANK": "0"}),
        mock.patch.object(train.Trainer, "init_distributed", lambda _trainer: dims),
        mock.patch.object(train.train_spec_module, "get_train_spec", lambda _name: spec),
        mock.patch.object(spec.model_cls, "init_weights", lambda _model, **_arguments: None),
    ):
        try:
            try:
                trainer = train.Trainer(job)
            except AssertionError as error:
                raise ValueError(f"torchtitan refuses training.options: {error}") from error
            yield trainer
        finally:
            if trainer is not None:
                trainer.close()
            # `Trainer` takes the garbage collection over for its own process.
            if was_gc_enabled:
                gc.enable()


def _generate_batches(trainer):
    """One micro-batch after another, as torchtitan's data loader gives them:
    `training.local_batch_size` sequences of `training.seq_len` tokens and their labels."""
    training = trainer.job_config.training
    shape = (training.local_batch_size, training.seq_len)
    token_count = trainer.model_args.vocab_size
    while True:
        yield {"input": torch.randint(0, token_count, shape)}, torch.randint(0, token_count, shape)


def run_train_steps(trainer, step_count: int) -> None:
    """`step_count` calls of `trainer.train_step`, each on its micro-batches."""
    batches = trainer.batch_generator(_generate_batches(trainer))
    for _step in range(step_count):
        trainer.step = _UNLOGGED_STEP
        trainer.train_step(batches)
