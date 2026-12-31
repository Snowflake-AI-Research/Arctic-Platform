# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Publish each RL step's generation-tower LoRA policy as a merged Diffusers transformer and reload it into a sampler.

A publish root holds one directory per published policy and a ``CURRENT`` pointer naming the current one::

    PUBLISH_ROOT/
        CURRENT                      {"version": 3, "path": "policy-00000003"}
        policy-00000001/             a Diffusers transformer directory (the export of ``export_diffusers``)
        policy-00000003/             ... plus ``policy.json``, {"version": 3}

``publish_policy`` merges the adapter with :func:`arctic_platform.generation.export.export_diffusers` into a fresh
policy directory, flushes it to disk and only then replaces ``CURRENT`` (written to a temporary file and renamed
over the old pointer, so a reader sees either the old pointer or the new one, never a partial one). Any failure
before that rename raises, removes what this publish wrote and leaves the previous policy current. Versions only
grow: a version at or below the current one is refused. After a successful publish the root keeps the new policy
and the one it replaced (a reload that read the old pointer still finds a whole policy) and removes older ones; a
removal that fails is logged and never raised.

``reload_policy`` reads ``CURRENT`` once, then streams every tensor of that policy's transformer, under its Diffusers
name with a ``transformer.`` prefix (``transformer.layers.0.self_attn.add_q_proj.weight``, ...; the keys a vLLM-Omni
Cosmos3 pipeline's ``load_weights`` takes; ``prefix=""`` gives the bare Diffusers names), into
``pipeline.load_weights`` and returns the version it loaded. A published policy is never modified; it is removed
only once two newer policies have been published. A reload that fails part way can leave the pipeline holding some
tensors of the new policy and some of the old one; the caller then reloads in full before sampling (no lock spans
a reload).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import re
import shutil
from collections.abc import Iterator
from pathlib import Path

import torch
from safetensors import safe_open

from arctic_platform.generation import names
from arctic_platform.generation.export import TRANSFORMER_CONFIG
from arctic_platform.generation.export import _transformer_shards
from arctic_platform.generation.export import export_diffusers

CURRENT = "CURRENT"
POLICY_MANIFEST = "policy.json"
LOCK = ".publish.lock"
POLICY_PREFIX = "policy-"
_POLICY_NAME = re.compile(r"policy-(\d{8,})")
WEIGHT_PREFIXES = ("", "transformer.")
DEFAULT_WEIGHT_PREFIX = "transformer."

logger = logging.getLogger(__name__)


def _fail(message: str) -> None:
    raise ValueError(f"Cannot sync the Cosmos3 policy: {message}")


def _check_version(version) -> int:
    if isinstance(version, bool) or not isinstance(version, int) or version < 0:
        _fail(f"version must be a non-negative integer, got {version!r}")
    return version


def policy_name(version: int) -> str:
    """The directory name of policy ``version`` under a publish root."""
    return f"{POLICY_PREFIX}{_check_version(version):08d}"


def _fsync_path(path: Path) -> None:
    flags = os.O_RDONLY | (os.O_DIRECTORY if path.is_dir() and hasattr(os, "O_DIRECTORY") else 0)
    fd = os.open(path, flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_tree(directory: Path) -> None:
    for path in sorted(directory.iterdir()):
        if path.is_file():
            _fsync_path(path)
    _fsync_path(directory)


def _write_json_atomically(path: Path, value: dict) -> None:
    """Write ``value`` to ``path`` through a temporary file in the same directory and one rename."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w") as handle:
            handle.write(json.dumps(value) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()
        raise
    _fsync_path(path.parent)


def _read_current(publish_root: Path) -> tuple[int, Path] | None:
    """The current policy's version and directory, or ``None`` when nothing was published yet."""
    pointer = publish_root / CURRENT
    if not pointer.is_file():
        return None
    try:
        value = json.loads(pointer.read_text())
    except json.JSONDecodeError as error:
        _fail(f"{pointer} is not valid JSON ({error})")
    if not isinstance(value, dict) or set(value) != {"version", "path"}:
        _fail(f"{pointer} must hold exactly 'version' and 'path', got {value!r}")
    version = value["version"]
    if isinstance(version, bool) or not isinstance(version, int) or version < 0:
        _fail(f"{pointer} names version {version!r}, which is not a non-negative integer")
    name = value["path"]
    if not isinstance(name, str) or name != policy_name(version):
        _fail(f"{pointer} names directory {name!r} for version {version}; expected {policy_name(version)!r}")
    directory = publish_root / name
    if not (directory / TRANSFORMER_CONFIG).is_file():
        _fail(f"{pointer} names {directory}, which is not a published Diffusers transformer")
    manifest_path = directory / POLICY_MANIFEST
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        _fail(f"{manifest_path} cannot be read ({error})")
    if not isinstance(manifest, dict) or manifest.get("version") != version:
        _fail(f"{manifest_path} records {manifest!r}, not version {version}")
    return version, directory


def current_policy(publish_root: str | os.PathLike) -> tuple[int, Path] | None:
    """The version and directory of the current policy under ``publish_root``, or ``None`` if there is none."""
    return _read_current(Path(publish_root))


@contextlib.contextmanager
def _publish_lock(publish_root: Path):
    """One publisher at a time per publish root."""
    with open(publish_root / LOCK, "a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def publish_policy(
    src_dir: str | os.PathLike,
    adapter_dir: str | os.PathLike,
    publish_root: str | os.PathLike,
    *,
    version: int,
) -> Path:
    """Merge the PEFT LoRA adapter at ``adapter_dir`` into the Diffusers transformer of the checkpoint at
    ``src_dir`` as policy ``version`` under ``publish_root`` and make it the current policy.

    Returns the published policy directory (a Diffusers transformer directory). ``version`` must be greater than
    the current version. After the new policy is current, policy directories older than the one it replaced are
    removed (a failed removal is logged). On any failure the exception propagates, nothing this call wrote is left behind and the
    previous policy stays current; ``src_dir`` and ``adapter_dir`` are only read."""
    _check_version(version)
    root = Path(publish_root)
    root.mkdir(parents=True, exist_ok=True)
    with _publish_lock(root):
        current = _read_current(root)
        if current is not None and version <= current[0]:
            _fail(f"version {version} is not newer than the current version {current[0]} in {root}")
        out = root / policy_name(version)
        previous = None if current is None else current[0]
        if out.exists():
            # Never current (its version is above the current one): what an interrupted publish left behind.
            if not out.is_dir() or out.is_symlink():
                _fail(f"{out} exists and is not a policy directory")
            shutil.rmtree(out)
        try:
            export_diffusers(src_dir, adapter_dir, out)
            _write_json_atomically(out / POLICY_MANIFEST, dict(version=version))
            _fsync_tree(out)
            _fsync_path(root)
            _write_json_atomically(root / CURRENT, dict(version=version, path=out.name))
        except BaseException:
            try:
                still_previous = _read_current(root) == current
            except ValueError:
                still_previous = False
            if still_previous:
                shutil.rmtree(out, ignore_errors=True)
            raise
        _remove_old_policies(root, keep=(version,) if previous is None else (version, previous))
        return out


def _remove_old_policies(root: Path, keep: tuple[int, ...]) -> None:
    """Remove the policy directories older than every version in ``keep``; failures are logged, not raised."""
    oldest_kept = min(keep)
    for path in sorted(root.iterdir()):
        match = _POLICY_NAME.fullmatch(path.name)
        if match is None or int(match.group(1)) >= oldest_kept:
            continue
        try:
            if path.is_symlink() or not path.is_dir():
                path.unlink()
            else:
                shutil.rmtree(path)
        except OSError as error:
            logger.warning("Could not remove the old policy %s: %s", path, error)


def iter_policy_weights(policy_dir: str | os.PathLike, *, prefix: str = "") -> Iterator[tuple[str, torch.Tensor]]:
    """Every tensor of the Diffusers transformer at ``policy_dir`` as ``(prefix + name, tensor)``, shard by shard,
    on CPU and in its stored dtype. The index (when the transformer is sharded) is checked against the shards."""
    directory = Path(policy_dir)
    weight_map = _transformer_shards(directory)
    for filename in sorted(set(weight_map.values())):
        with safe_open(str(directory / filename), framework="pt", device="cpu") as handle:
            for name in sorted(handle.keys()):
                yield prefix + name, handle.get_tensor(name)


def reload_policy(pipeline, publish_root: str | os.PathLike, *, prefix: str = DEFAULT_WEIGHT_PREFIX) -> int:
    """Load the current policy under ``publish_root`` into ``pipeline`` through ``pipeline.load_weights(weights)``,
    an iterable of ``(name, tensor)`` holding every transformer tensor under its Diffusers name, each prefixed with
    ``prefix``: ``"transformer."`` (the default, the keys a vLLM-Omni Cosmos3 pipeline takes) or ``""``. Returns
    the version loaded.

    ``load_weights`` may return the collection of names it loaded, in the pipeline's own namespace, and the check
    follows vLLM-Omni's Cosmos3 pipeline (0.34): it maps each key it is given through ``_remap_ckpt_key`` (dropping a
    key that maps to ``None``), keeps a weight only when the mapped name is one of its own parameters, skips names
    pipeline parallelism leaves on another stage, and returns the names it loaded. So only the generation-tower
    tensors a policy changes are expected back (:func:`arctic_platform.generation.names.is_generation_checkpoint_name`;
    the sound, action and other source tensors a pipeline may not build are not), each mapped through
    ``_remap_ckpt_key`` when the pipeline has one, less the names vLLM's ``is_pp_missing_parameter`` reports missing
    on this stage (checked only when vLLM is importable); every one of them must be in the returned set. The expected
    names are not intersected with the pipeline's own parameters, so a tower name the pipeline maps wrongly still
    fails. When ``load_weights`` returns ``None`` nothing is checked beyond consumption, so such a pipeline must
    itself raise on a name it does not take.

    Raises ``FileNotFoundError`` when no policy has been published and ``ValueError`` when the pointer or the policy
    is malformed, when ``load_weights`` returns without consuming every tensor, or when the names it returns miss one
    of the published tensors. On any failure the pipeline may hold a mix of the old and the new policy (some tensors
    loaded, the rest not): reload in full before sampling from it."""
    if prefix not in WEIGHT_PREFIXES:
        _fail(f"prefix must be one of {WEIGHT_PREFIXES!r}, got {prefix!r}")
    load_weights = getattr(pipeline, "load_weights", None)
    if not callable(load_weights):
        raise TypeError(f"{type(pipeline).__name__} has no load_weights(weights) method")
    root = Path(publish_root)
    current = _read_current(root)
    if current is None:
        raise FileNotFoundError(f"no policy has been published under {root} (no {root / CURRENT})")
    version, directory = current
    published = {prefix + name for name in _transformer_shards(directory)}
    total = len(published)
    consumed = 0

    def weights() -> Iterator[tuple[str, torch.Tensor]]:
        nonlocal consumed
        for item in iter_policy_weights(directory, prefix=prefix):
            consumed += 1
            yield item

    loaded = load_weights(weights())
    if consumed != total:
        _fail(f"load_weights consumed {consumed} of the {total} tensors of policy {version} in {directory}")
    if loaded is not None:
        expected = _expected_loaded_names(pipeline, published, prefix)
        missing = sorted(expected - set(loaded))
        if missing:
            _fail(
                f"load_weights loaded {len(expected) - len(missing)} of the {len(expected)} tensors of policy "
                f"{version} in {directory} it was expected to load; it did not load {missing[:5]}"
            )
    return version


def _expected_loaded_names(pipeline, published: set[str], prefix: str) -> set[str]:
    """The names ``pipeline.load_weights`` must report for ``published``: the generation-tower tensors, mapped through
    the pipeline's ``_remap_ckpt_key`` when it has one (a name it maps to ``None`` it drops), less those pipeline
    parallelism leaves to another stage."""
    remap = getattr(pipeline, "_remap_ckpt_key", None)
    pp_missing = _pp_missing_check(pipeline)
    expected = set()
    for name in published:
        if not names.is_generation_checkpoint_name(name[len(prefix) :]):
            continue
        mapped = remap(name) if callable(remap) else name
        if mapped is None:
            continue
        if pp_missing is not None and pp_missing(mapped, pipeline):
            continue
        expected.add(mapped)
    return expected


def _pp_missing_check(pipeline):
    """vLLM's ``is_pp_missing_parameter(name, model)``, the check vLLM-Omni's pipelines skip weights with, or ``None``
    when vLLM is not importable (no pipeline-parallel stage can exist then) or ``pipeline`` is not a torch module (the
    helper walks the model's modules)."""
    if not isinstance(pipeline, torch.nn.Module):
        return None
    try:
        from vllm.model_executor.models.utils import is_pp_missing_parameter
    except ImportError:
        return None
    return is_pp_missing_parameter
