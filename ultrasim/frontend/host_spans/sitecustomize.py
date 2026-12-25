# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""On every Ray worker's PYTHONPATH: wraps each target of `targets.targets` and of the target files
in `$HOST_SPANS_TARGETS` (`targets.extra_targets`) when its module is imported (no framework import
at startup), one JSON line a span to `$HOST_SPANS_DIR/spans.<pid>.jsonl`; no profiler, no
synchronize. `HOST_SPANS_BUILTIN=0` wraps only the target files' targets, none of `targets.targets`.

`targets.py` is loaded by its path, so no framework process imports the `ultrasim` package."""

from __future__ import annotations

import contextvars
import dataclasses
import functools
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import itertools
import json
import multiprocessing
import os
import re
import sys
import threading
import time
from pathlib import Path
from types import ModuleType
from typing import Callable


def _load_targets() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_host_spans_targets", Path(__file__).with_name("targets.py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    builtin = () if os.environ.get("HOST_SPANS_BUILTIN") == "0" else module.targets
    module.targets = (*builtin, *module.extra_targets(os.environ.get("HOST_SPANS_TARGETS")))
    return module


_targets_module = _load_targets()
Target = _targets_module.Target
_directory = os.environ.get("HOST_SPANS_DIR")
_current = contextvars.ContextVar("host_span", default=None)
_ids = itertools.count(1)
_lock = threading.RLock()
_state = {
    "pid": None,
    "file": None,
    "role": None,
    "role_pid": None,
    "empty_span_ns": None,
    "query_ns": None,
    "sink": None,
}
_unwritten = {"count_ns": 0, "passthrough_queries": 0}
_moves = threading.local()
_move_scopes = {"open": 0, "originals": {}}
_open_targets = {}
_call_scopes = {}
# a looped target's watched code -> (its first line, its after line, the target); an open span's
# loop -> [stream idle at entry, t0, t1, stream idle at exit]
_loop_lines = {"tool": None, "watched": set(), "code": {}}
_loops = {}


class _Finder(importlib.abc.MetaPathFinder):
    """Patches a target module once, after its own `exec_module`; removes itself when no module is
    left."""

    def __init__(self, pending: dict[str, list[Target]]) -> None:
        self.pending = pending

    def find_spec(self, name: str, path, target=None) -> importlib.machinery.ModuleSpec | None:
        if name not in self.pending:
            return None
        module_targets = self.pending.pop(name)
        if not self.pending:
            sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def patched_exec_module(module):
            exec_module(module)
            _patch(module, module_targets)

        spec.loader.exec_module = patched_exec_module
        return spec


def _patch(module: ModuleType, module_targets: list[Target]) -> None:
    """Replace each target's attribute on `module` by `_spanned` of it; a target on a `@ray.remote`
    class is left to `_hook_actor_loading`, since Ray builds the actor from a pickled copy of the
    class, never the module's.
    """
    if module.__name__ == "ray._private.function_manager":
        _hook_actor_loading(module)
    for target in module_targets:
        path = target.function.split(":", 1)[1].split(".")
        owner = module
        try:
            for name in path[:-1]:
                owner = getattr(owner, name)
            if hasattr(owner, "__ray_metadata__"):
                continue
            _patch_attribute(owner, path[-1], target)
        except AttributeError as error:
            print(
                f"HOST_SPANS missing {target.function} in pid {os.getpid()}: {error!r}", flush=True
            )


def _patch_attribute(owner: object, name: str, target: Target) -> None:
    raw = inspect.getattr_static(owner, name)
    if isinstance(raw, staticmethod):
        setattr(owner, name, staticmethod(_spanned(raw.__func__, target)))
    elif isinstance(raw, classmethod):
        setattr(owner, name, classmethod(_spanned(raw.__func__, target)))
    else:
        setattr(owner, name, _spanned(getattr(owner, name), target))


def _hook_actor_loading(function_manager: ModuleType) -> None:
    """Patch each target on a `@ray.remote` class ("module:Class.method") on the class Ray loads for
    the actor, before Ray reads its methods."""
    manager = function_manager.FunctionActorManager
    load = manager._load_actor_class_from_gcs

    @functools.wraps(load)
    def loaded(self, job_id, descriptor):
        actor_class = load(self, job_id, descriptor)
        prefix = f"{descriptor.module_name}:{descriptor.class_name}."
        class_targets = [
            target for target in _targets_module.targets if target.function.startswith(prefix)
        ]
        if not class_targets:
            return actor_class
        # Ray unpickles the class by value, so its worker may not have imported its module yet
        module = importlib.import_module(descriptor.module_name)
        if not hasattr(getattr(module, descriptor.class_name, None), "__ray_metadata__"):
            # a plain class made an actor by `ray.remote(cls)`: its module patch already holds
            return actor_class
        for target in class_targets:
            try:
                _patch_attribute(actor_class, target.function[len(prefix) :], target)
            except AttributeError as error:
                print(
                    f"HOST_SPANS missing {target.function} in pid {os.getpid()}: {error!r}",
                    flush=True,
                )
        return actor_class

    manager._load_actor_class_from_gcs = loaded


def _does_move_loop(target: Target) -> bool:
    """A leaf whose tensor moves are its loop's items: their bytes are its count and they write no
    span."""
    return target.moves_tensors and target.mechanism is not None


def _watch_loop(target: Target) -> None:
    """Once a process, `target.loop`'s two statements resolved to their line numbers and its
    function's code given line events (`sys.monitoring`); every other line of it is disabled at its
    first event, so a call pays two events.
    """
    with _lock:
        if target.function in _loop_lines["watched"]:
            return
        _loop_lines["watched"].add(target.function)
    loop = target.loop
    try:
        owner, name = _call_owner(loop.function)
        function = inspect.unwrap(inspect.getattr_static(owner, name))
        source, start = inspect.getsourcelines(function)
        stripped = [text.strip() for text in source]
        first_line = start + stripped.index(loop.first)
        after_line = start + stripped.index(loop.after)
    except (KeyError, AttributeError, OSError, TypeError, ValueError) as error:
        print(
            f"HOST_SPANS missing loop {loop.function} in pid {os.getpid()}: {error!r}", flush=True
        )
        return
    monitoring = sys.monitoring
    with _lock:
        if _loop_lines["tool"] is None:
            tool = next(tool for tool in (3, 4, 0, 1, 2, 5) if monitoring.get_tool(tool) is None)
            monitoring.use_tool_id(tool, "host_spans")
            monitoring.register_callback(tool, monitoring.events.LINE, _loop_line)
            _loop_lines["tool"] = tool
        _loop_lines["code"][function.__code__] = (first_line, after_line, target)
        monitoring.set_local_events(_loop_lines["tool"], function.__code__, monitoring.events.LINE)


def _loop_line(code, line: int):
    """A line event of a watched code: its first line opens the loop of the open span of its target,
    its after line closes it, once a call; another line is disabled."""
    first_line, after_line, target = _loop_lines["code"][code]
    if line != first_line and line != after_line:
        return sys.monitoring.DISABLE
    span_id = _current.get()
    if _open_targets.get(span_id) is not target:
        return None
    loop = _loops.get(span_id)
    if line == first_line and loop is None:
        stream_idle = _stream_idle()
        _loops[span_id] = [stream_idle, time.perf_counter_ns(), None, None]
    elif line == after_line and loop is not None and loop[2] is None:
        loop[2] = time.perf_counter_ns()
        loop[3] = _stream_idle()
    return None


def _begin(target: Target, args: tuple, kwargs: dict) -> list:
    if target.loop is not None:
        _watch_loop(target)
    stream_idle = _stream_idle()
    if target.moves_tensors:
        _enter_moves(_does_move_loop(target))
    if target.calls:
        _enter_calls(target)
    count = (
        None if target.per_item or _does_move_loop(target) else _read_count(target, args, kwargs)
    )
    parent = _current.get()
    span_id = next(_ids)
    _current.set(span_id)
    _open_targets[span_id] = target
    _write(
        {
            "kind": "entry",
            "pid": os.getpid(),
            "id": span_id,
            "parent": parent,
            "target": target.function,
        }
    )
    return [span_id, parent, count, stream_idle, time.process_time_ns(), time.perf_counter_ns()]


def _read_count(target: Target, args: tuple, kwargs: dict) -> int | None:
    started = time.perf_counter_ns()
    try:
        return target.count_reader(*args, **kwargs)
    except Exception as error:
        print(f"HOST_SPANS count unread {target.function}: {error!r}", flush=True)
        return None
    finally:
        with _lock:
            _unwritten["count_ns"] += time.perf_counter_ns() - started


def _end(target: Target, state: list) -> None:
    t1_ns = time.perf_counter_ns()
    cpu1_ns = time.process_time_ns()
    stream_idle_exit = _stream_idle()
    span_id, parent, count, stream_idle, cpu0_ns, t0_ns = state
    _current.set(parent)
    _open_targets.pop(span_id, None)
    if target.moves_tensors:
        moved_bytes = _exit_moves()
        if _does_move_loop(target):
            count = moved_bytes
    if target.calls:
        _exit_calls(target)
    mechanism = target.mechanism
    if target.loop is not None:
        count = _end_loop_leaf(target, span_id, count)
        mechanism = f"{mechanism}_call"
    _write_span(
        {
            "role": _role(),
            "pid": os.getpid(),
            "id": span_id,
            "parent": parent,
            "target": target.function,
            "engine": target.engine,
            "mechanism": mechanism,
            "kind": target.kind,
            "t0_ns": t0_ns,
            "t1_ns": t1_ns,
            "count": count,
            "stream_idle": stream_idle,
            "stream_idle_exit": stream_idle_exit,
            "cpu0_ns": cpu0_ns,
            "cpu1_ns": cpu1_ns,
        }
    )


def _end_loop_leaf(target: Target, span_id: int, count: int | None) -> int | None:
    """Write the loop of a looped target's span, a child leaf `<mechanism>` with the call's count;
    returns the call's count: 1, 0 with no item, None (unread) when its loop never closed."""
    loop = _loops.pop(span_id, None)
    if count is None or count == 0:
        return count
    if loop is None or loop[2] is None:
        return None
    stream_idle, t0_ns, t1_ns, stream_idle_exit = loop
    _write_span(
        {
            "role": _role(),
            "pid": os.getpid(),
            "id": next(_ids),
            "parent": span_id,
            "target": target.loop.function,
            "engine": target.engine,
            "mechanism": target.mechanism,
            "kind": "leaf",
            "t0_ns": t0_ns,
            "t1_ns": t1_ns,
            "count": count,
            "stream_idle": stream_idle,
            "stream_idle_exit": stream_idle_exit,
            "loop": True,
        }
    )
    return 1


def _scoped_attributes() -> list[tuple[object, str, Callable]]:
    torch = sys.modules["torch"]
    return [
        (torch.Tensor, "to", functools.partial(_moving, "to")),
        (torch.Tensor, "copy_", functools.partial(_moving, "copy_")),
        (torch, "empty", _pinning),
        (torch.TypedStorage, "resize_", _resizing),
    ]


def _enter_moves(loop: bool) -> None:
    """Open a tensor-move scope in this thread (`loop`: its moves only add their bytes to it); the
    first open scope of the process wraps `Tensor.to`, `Tensor.copy_`, `torch.empty` and
    `TypedStorage.resize_`."""
    with _lock:
        if _move_scopes["open"] == 0:
            for owner, name, wrap in _scoped_attributes():
                _move_scopes["originals"][(owner, name)] = (
                    getattr(owner, name),
                    name in owner.__dict__,
                )
                setattr(owner, name, wrap(getattr(owner, name)))
        _move_scopes["open"] += 1
    _moves.depth = getattr(_moves, "depth", 0) + 1
    if not hasattr(_moves, "scopes"):
        _moves.scopes = []
    _moves.scopes.append([loop, 0])


def _is_in_loop() -> bool:
    """This thread's innermost move scope is a loop leaf's."""
    scopes = getattr(_moves, "scopes", None)
    return bool(scopes) and scopes[-1][0]


def _exit_moves() -> int:
    """Close this thread's scope and return the bytes its moves added; the last open scope of the
    process restores the wrapped attributes."""
    _moves.depth -= 1
    _loop, moved_bytes = _moves.scopes.pop()
    with _lock:
        _move_scopes["open"] -= 1
        if _move_scopes["open"] == 0:
            for (owner, name), (original, owned) in _move_scopes["originals"].items():
                if owned:
                    setattr(owner, name, original)
                else:
                    delattr(owner, name)
    return moved_bytes


def _call_owner(function: str) -> tuple[object, str]:
    """The object holding a "module:qualname" function and its attribute name."""
    module_name, qualname = function.split(":", 1)
    path = qualname.split(".")
    owner = sys.modules[module_name]
    for name in path[:-1]:
        owner = getattr(owner, name)
    return owner, path[-1]


def _enter_calls(target: Target) -> None:
    """The first open span of `target` in the process wraps each of its `calls`; a wrapped call is
    spanned only when the current span is an open span of `target`."""
    with _lock:
        scope = _call_scopes.setdefault(target.function, {"open": 0, "originals": []})
        if scope["open"] == 0:
            for call in target.calls:
                try:
                    owner, name = _call_owner(call.function)
                    original = getattr(owner, name)
                except (KeyError, AttributeError) as error:
                    print(
                        f"HOST_SPANS missing {call.function} in pid {os.getpid()}: {error!r}",
                        flush=True,
                    )
                    continue
                scope["originals"].append((owner, name, original, name in owner.__dict__))
                setattr(owner, name, _direct(original, call, target))
        scope["open"] += 1


def _exit_calls(target: Target) -> None:
    """The last open span of `target` in the process restores its calls."""
    with _lock:
        scope = _call_scopes[target.function]
        scope["open"] -= 1
        if scope["open"] == 0:
            for owner, name, original, owned in scope["originals"]:
                if owned:
                    setattr(owner, name, original)
                else:
                    delattr(owner, name)
            scope["originals"] = []


def _direct(original: Callable, call: Target, target: Target) -> Callable:
    spanned = _spanned(original, call)

    @functools.wraps(original)
    def called(*args, **kwargs):
        if _open_targets.get(_current.get()) is target:
            return spanned(*args, **kwargs)
        return original(*args, **kwargs)

    return called


def _write_scoped_leaf(
    target: str, mechanism: str, t0_ns: int, t1_ns: int, count: int, stream_idle
) -> None:
    _write_span(
        {
            "role": _role(),
            "pid": os.getpid(),
            "id": next(_ids),
            "parent": _current.get(),
            "target": target,
            "engine": "torch",
            "mechanism": mechanism,
            "kind": "leaf",
            "t0_ns": t0_ns,
            "t1_ns": t1_ns,
            "count": count,
            "stream_idle": stream_idle,
            "stream_idle_exit": _stream_idle(),
        }
    )


def _count_passthrough(stream_idle: bool | None) -> None:
    """Charge a stream query whose call wrote no span to the process's next span line."""
    if stream_idle is not None:
        with _lock:
            _unwritten["passthrough_queries"] += 1


def _pinning(original: Callable) -> Callable:
    """`torch.empty` that records a `pinned_allocation` leaf (count = bytes) for `pin_memory=True`
    inside an open scope of this thread."""

    def allocated(*args, **kwargs):
        if not kwargs.get("pin_memory") or not getattr(_moves, "depth", 0) or _is_in_loop():
            return original(*args, **kwargs)
        stream_idle = _stream_idle()
        t0_ns = time.perf_counter_ns()
        result = original(*args, **kwargs)
        t1_ns = time.perf_counter_ns()
        _write_scoped_leaf(
            "torch:empty",
            "pinned_allocation",
            t0_ns,
            t1_ns,
            result.numel() * result.element_size(),
            stream_idle,
        )
        return result

    return allocated


def _resizing(original: Callable) -> Callable:
    """`TypedStorage.resize_` that records a `storage_free` or `storage_allocate` leaf (count =
    bytes freed or allocated) inside an open scope of this thread."""

    def resized(self, *args, **kwargs):
        if not getattr(_moves, "depth", 0) or _is_in_loop():
            return original(self, *args, **kwargs)
        before_bytes = self.nbytes()
        stream_idle = _stream_idle()
        t0_ns = time.perf_counter_ns()
        result = original(self, *args, **kwargs)
        t1_ns = time.perf_counter_ns()
        after_bytes = self.nbytes()
        if after_bytes != before_bytes:
            mechanism = "storage_free" if after_bytes < before_bytes else "storage_allocate"
            _write_scoped_leaf(
                "torch:TypedStorage.resize_",
                mechanism,
                t0_ns,
                t1_ns,
                abs(after_bytes - before_bytes),
                stream_idle,
            )
        else:
            _count_passthrough(stream_idle)
        return result

    return resized


def _crossed_bytes(name: str, tensor, result, args: tuple, kwargs: dict) -> int:
    """The bytes a `Tensor.to` or `Tensor.copy_` moved across devices, 0 on one device."""
    if name == "to":
        source, moved_tensor = tensor, result
    else:
        source, moved_tensor = (args[0] if args else kwargs["src"]), tensor
    if source.device.type == moved_tensor.device.type:
        return 0
    return moved_tensor.numel() * moved_tensor.element_size()


def _moving(name: str, original: Callable) -> Callable:
    """`Tensor.<name>` that records a `tensor_move_<h2d|d2h>` leaf (count = bytes) when it crosses
    devices inside an open scope of this thread, and passes through otherwise."""

    def moved(self, *args, **kwargs):
        if not getattr(_moves, "depth", 0):
            return original(self, *args, **kwargs)
        if _is_in_loop():
            result = original(self, *args, **kwargs)
            _moves.scopes[-1][1] += _crossed_bytes(name, self, result, args, kwargs)
            return result
        stream_idle = _stream_idle()
        t0_ns = time.perf_counter_ns()
        result = original(self, *args, **kwargs)
        t1_ns = time.perf_counter_ns()
        if name == "to":
            source, destination = self.device.type, result.device.type
            moved_tensor = result
        else:
            source_tensor = args[0] if args else kwargs["src"]
            source, destination = source_tensor.device.type, self.device.type
            moved_tensor = self
        if source == destination:
            _count_passthrough(stream_idle)
            return result
        direction = {("cpu", "cuda"): "h2d", ("cuda", "cpu"): "d2h"}.get(
            (source, destination), f"{source}_to_{destination}"
        )
        _write_scoped_leaf(
            f"torch:Tensor.{name}",
            f"tensor_move_{direction}",
            t0_ns,
            t1_ns,
            moved_tensor.numel() * moved_tensor.element_size(),
            stream_idle,
        )
        return result

    return moved


def _spanned(function: Callable, target: Target) -> Callable:
    """`perf_counter_ns` at entry and exit; the parent from this thread's (or task's) span context;
    `current_stream().query()` at entry once CUDA is initialised; async functions spanned to their
    completion, a sync function to its return (an awaitable it returns is returned untouched),
    except that a sync function wrapping an async one (`auto_await`) called from a coroutine is
    spanned to its completion; a `per_item` generator, sync or async, spanned once over the loop
    that consumes it (`_begin_loop`); a target with `roles`, sync or async, spanned only in a
    process of one of them (elsewhere it returns the function's result, a coroutine untouched).
    """
    if target.roles:
        return _spanned_in_roles(function, target)
    if target.per_item and inspect.isgeneratorfunction(function):
        return _spanned_sync_items(function, target)
    if target.per_item:
        return _spanned_async_items(function, target)
    if inspect.iscoroutinefunction(function):
        return _spanned_async(function, target)
    return _spanned_sync(function, target)


def _spanned_in_roles(function: Callable, target: Target) -> Callable:
    spanned_in_role = _spanned(function, dataclasses.replace(target, roles=()))

    @functools.wraps(function)
    def gated(*args, **kwargs):
        if _role() in target.roles:
            return spanned_in_role(*args, **kwargs)
        return function(*args, **kwargs)

    return gated


def _spanned_sync_items(function: Callable, target: Target) -> Callable:
    @functools.wraps(function)
    def spanned_sync_items(*args, **kwargs):
        items = function(*args, **kwargs)
        loop = _begin_loop(target)
        try:
            result = yield from _CountedItems(items, target, loop)
        except BaseException:
            _end_beside(_end_loop, target, loop)
            raise
        _end_loop(target, loop)
        return result

    return spanned_sync_items


def _spanned_async_items(function: Callable, target: Target) -> Callable:
    @functools.wraps(function)
    async def spanned_items(*args, **kwargs):
        items = function(*args, **kwargs)
        loop = _begin_loop(target)
        try:
            async for item in items:
                loop[2] += _read_count(target, (item,), {}) or 0
                yield item
        except BaseException:
            _end_beside(_end_loop, target, loop)
            raise
        _end_loop(target, loop)

    return spanned_items


def _spanned_async(function: Callable, target: Target) -> Callable:
    @functools.wraps(function)
    async def spanned_async(*args, **kwargs):
        state = _begin(target, args, kwargs)
        try:
            result = await function(*args, **kwargs)
        except BaseException:
            _end_beside(_end, target, state)
            raise
        _end(target, state)
        return result

    return spanned_async


def _spanned_sync(function: Callable, target: Target) -> Callable:
    spanned_async = _spanned_async(function, target)
    wraps_async = inspect.iscoroutinefunction(inspect.unwrap(function))

    @functools.wraps(function)
    def spanned(*args, **kwargs):
        # auto_await hands its coroutine only to an awaiting caller frame, and this frame stands
        # between them
        caller_awaits = inspect.currentframe().f_back.f_code.co_flags & inspect.CO_COROUTINE
        if wraps_async and caller_awaits:
            return spanned_async(*args, **kwargs)
        state = _begin(target, args, kwargs)
        try:
            result = function(*args, **kwargs)
        except BaseException:
            _end_beside(_end, target, state)
            raise
        _end(target, state)
        return result

    return spanned


def _end_beside(end: Callable, target: Target, state: list) -> None:
    """`end` while the hooked function's own exception propagates: an exception of the instrument's
    is printed, never raised in its place."""
    try:
        end(target, state)
    except Exception as error:
        print(f"HOST_SPANS span end failed {target.function}: {error!r}", flush=True)


class _CountedItems:
    """A per-item generator's items, each counted into its loop span as it passes; `send`, `throw`
    and `close` reach the generator, so `yield from` over it is the generator itself to its
    consumer."""

    def __init__(self, items, target: Target, loop: list):
        self.items, self.target, self.loop = items, target, loop

    def __iter__(self):
        return self

    def _counted(self, item):
        self.loop[2] += _read_count(self.target, (item,), {}) or 0
        return item

    def __next__(self):
        return self._counted(next(self.items))

    def send(self, value):
        return self._counted(self.items.send(value))

    def throw(self, *error):
        return self._counted(self.items.throw(*error))

    def close(self):
        self.items.close()


def _begin_loop(target: Target) -> list:
    """A `per_item` generator's loop span, opened at its consumer's first pull: it is never the
    current span, so the spans its consumer opens inside it stay its siblings (`closure` takes them
    out of its time)."""
    stream_idle = _stream_idle()
    span_id = next(_ids)
    parent = _current.get()
    _write(
        {
            "kind": "entry",
            "pid": os.getpid(),
            "id": span_id,
            "parent": parent,
            "target": target.function,
        }
    )
    return [span_id, parent, 0, stream_idle, time.process_time_ns(), time.perf_counter_ns()]


def _end_loop(target: Target, state: list) -> None:
    t1_ns = time.perf_counter_ns()
    cpu1_ns = time.process_time_ns()
    span_id, parent, count, stream_idle, cpu0_ns, t0_ns = state
    _write_span(
        {
            "role": _role(),
            "pid": os.getpid(),
            "id": span_id,
            "parent": parent,
            "target": target.function,
            "engine": target.engine,
            "mechanism": target.mechanism,
            "kind": target.kind,
            "t0_ns": t0_ns,
            "t1_ns": t1_ns,
            "count": count,
            "stream_idle": stream_idle,
            "stream_idle_exit": _stream_idle(),
            "cpu0_ns": cpu0_ns,
            "cpu1_ns": cpu1_ns,
            "loop": True,
        }
    )


def _query_stream(torch: ModuleType) -> bool | None:
    if not torch.cuda.is_initialized() or torch.cuda.is_current_stream_capturing():
        return None
    return bool(torch.cuda.current_stream().query())


def _stream_idle() -> bool | None:
    """The current stream's `query()` once CUDA is initialised; the first answered call times 1000
    whole queries for the OVERHEAD line."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    idle = _query_stream(torch)
    if idle is not None and _state["query_ns"] is None:
        queries = 1000
        started = time.perf_counter_ns()
        for _ in range(queries):
            _query_stream(torch)
        _state["query_ns"] = (time.perf_counter_ns() - started) / queries
        _write(
            {
                "kind": "overhead",
                "role": _role(),
                "pid": os.getpid(),
                "query_ns": _state["query_ns"],
                "torch_threads": torch.get_num_threads(),
            }
        )
    return idle


def _role() -> str:
    """The process's role, its Ray actor class, resolved once a process; else its process name less
    the rank. A Ray worker whose actor is not created yet answers its process name uncached, so its
    role resolves once it is.
    """
    pid = os.getpid()
    if _state["role_pid"] != pid:
        role = None
        is_cached = True
        ray = sys.modules.get("ray")
        if ray is not None and ray.is_initialized():
            try:
                actor = ray.get_runtime_context().current_actor
                role = actor._ray_actor_creation_function_descriptor.class_name
            except Exception:
                is_cached = False
        if role is None:
            role = re.sub(r"[-_]?\d+$", "", multiprocessing.current_process().name)
        if not is_cached:
            return role
        _state["role"] = role
        _state["role_pid"] = pid
    return _state["role"]


def _write_span(line: dict) -> None:
    """`_write` a span line with the count readers' ns and the pass-through stream queries since the
    previous one."""
    with _lock:
        line.update(_unwritten)
        _unwritten.update(count_ns=0, passthrough_queries=0)
        _write(line)


def _write(line: dict) -> None:
    """Append one line to `$HOST_SPANS_DIR/spans.<pid>.jsonl`; a failure is printed, never raised
    into the hooked call."""
    try:
        text = json.dumps(line) + "\n"
        with _lock:
            if _state["sink"] is not None:
                _state["sink"].write(text)
                return
            pid = os.getpid()
            if _state["pid"] != pid:
                _state["pid"] = pid
                _state["file"] = open(Path(_directory) / f"spans.{pid}.jsonl", "a", buffering=1)
                overhead = {
                    "kind": "overhead",
                    "role": _role(),
                    "pid": pid,
                    "empty_span_ns": _state["empty_span_ns"],
                }
                _state["file"].write(json.dumps(overhead) + "\n")
            _state["file"].write(text)
    except Exception as error:
        print(
            f"HOST_SPANS unwritten {line.get('target')} in pid {os.getpid()}: {error!r}", flush=True
        )


def _time_empty_spans(spans: int = 100_000) -> float:
    """ns of one empty span, timed in-process at startup for the OVERHEAD line."""
    empty = _spanned(lambda: None, Target("host_spans:empty", "none", "empty"))
    with open(os.devnull, "w", buffering=1) as sink:
        _state["sink"] = sink
        started = time.perf_counter_ns()
        for _ in range(spans):
            empty()
        elapsed = time.perf_counter_ns() - started
        _state["sink"] = None
    _state["role_pid"] = None
    _unwritten.update(count_ns=0, passthrough_queries=0)
    return elapsed / spans


def _install() -> None:
    _state["empty_span_ns"] = _time_empty_spans()
    pending = {}
    for target in _targets_module.targets:
        module_name = target.function.split(":", 1)[0]
        pending.setdefault(module_name, []).append(target)
    pending.setdefault("ray._private.function_manager", [])
    # a built-in module's loader is the shared BuiltinImporter class, so the finder must never patch
    # one
    for module_name in [name for name in pending if name in sys.builtin_module_names]:
        importlib.import_module(module_name)
    for module_name in [name for name in pending if name in sys.modules]:
        _patch(sys.modules[module_name], pending.pop(module_name))
    if pending:
        sys.meta_path.insert(0, _Finder(pending))


if _directory:
    _install()
