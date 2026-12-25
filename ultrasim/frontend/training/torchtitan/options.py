# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The options a torchtitan training experiment may set. Imports no framework, so an experiment
is read where torchtitan is absent."""

# The options `training.options` may set (name to type): fields of torchtitan's `JobConfig`, named
# as its command line names them (`--parallelism.tensor_parallel_degree`); a user adds an option
# by adding its row. A parallelism the adapter does not carry (pipeline, context, expert) has no
# row, so it is refused as an unknown key.
TORCHTITAN_OPTIONS: dict[str, type] = {
    "parallelism.data_parallel_shard_degree": int,
    "parallelism.tensor_parallel_degree": int,
    "parallelism.disable_loss_parallel": bool,
    "training.local_batch_size": int,
    "training.seq_len": int,
    "training.max_norm": float,
    "training.mixed_precision_param": str,
    "activation_checkpoint.mode": str,
}


def parse_model_name_and_flavor(model: str) -> tuple[str, str]:
    """torchtitan's model name and flavor from an experiment's `model`, `<name>/<flavor>`
    (`llama3/8B`). Raises `ValueError` for any other form."""
    name, separator, flavor = model.partition("/")
    if not (name and separator and flavor) or "/" in flavor:
        raise ValueError(
            f"model {model!r}: a torchtitan experiment names torchtitan's model and flavor as "
            "<name>/<flavor>, such as llama3/8B"
        )
    return name, flavor
