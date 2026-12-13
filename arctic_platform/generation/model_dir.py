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
"""Write a servable Diffusers model directory for a trained Cosmos3 generation tower.

A Diffusers pipeline server (vLLM-Omni's Cosmos3 pipeline, for one) loads a plain model directory: a
``model_index.json`` naming the pipeline's components, one subfolder per component (``vae/``, ``scheduler/``,
``text_tokenizer/``, ...) and the ``transformer/`` component with its ``config.json`` and
``diffusion_pytorch_model*.safetensors`` shards. :func:`write_model_dir` writes that directory from the source
checkpoint (in the published Cosmos3 layout) and what a training job changed:

- ``model_index.json`` and every component it names other than ``transformer`` are copied byte for byte, and so is
  ``transformer/config.json``;
- the transformer shards keep the source's file names, tensor names, dtypes and shapes. With ``adapter_dir`` (a PEFT
  LoRA adapter saved against the training model, ``base_model.model.<parameter module>.lora_A.weight`` / ``lora_B``)
  each targeted generation-tower weight becomes ``W + scale * (B @ A)``, merged as
  :func:`arctic_platform.generation.export.merge_lora_weight` merges (float32 accumulation, one cast to the stored
  dtype, ``scale = lora_alpha / r``) after each module's training-model name is translated to its Diffusers name
  (:mod:`arctic_platform.generation.names`). With ``tower_tensors`` (parameter name -> tensor, as the training model
  names its generation-tower parameters) each tensor replaces the source tensor of the same Diffusers name, cast to
  the stored dtype. Every other tensor is copied unchanged.

The directory also holds ``provenance.json`` (not a pipeline component): which transformer tensors are trained and
which, with every other file, are the source's.

An adapter or a tensor that does not translate to a generation-tower tensor of the source (a reasoner or vision
module, a shape that does not match, an adapter option the merge does not implement) is refused with a
``ValueError`` before anything is written. :func:`check_model_dir` makes the same decision from the adapter config
and shapes alone, so a training job can tell at its start whether its checkpoints can carry a model directory. The output is staged next to ``out_dir`` and renamed into place, so a
failure leaves no partial directory. The source is only read.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from arctic_platform.generation import names
from arctic_platform.generation.export import TRANSFORMER_CONFIG
from arctic_platform.generation.export import TRANSFORMER_INDEX
from arctic_platform.generation.export import TRANSFORMER_SUBFOLDER
from arctic_platform.generation.export import _is_set
from arctic_platform.generation.export import _matches
from arctic_platform.generation.export import _tensor_shapes
from arctic_platform.generation.export import _transformer_shards
from arctic_platform.generation.export import _write_index
from arctic_platform.generation.export import check_lora_config
from arctic_platform.generation.export import merge_lora_weight
from arctic_platform.generation.export import read_lora_adapter

MODEL_INDEX = "model_index.json"
# What the directory records about its tensors (trained or the source's); not a pipeline component.
PROVENANCE = "provenance.json"

_LINEAR_DTYPES = ("F32", "F16", "BF16", "F64")


def _fail(message: str) -> NoReturn:
    raise ValueError(f"Cannot write the Cosmos3 model directory: {message}")


def is_model_dir(path: str | os.PathLike) -> bool:
    """Whether ``path`` is a servable Diffusers model directory: ``model_index.json`` beside
    ``transformer/config.json``."""
    path = Path(path)
    return (path / MODEL_INDEX).is_file() and (path / TRANSFORMER_SUBFOLDER / TRANSFORMER_CONFIG).is_file()


def pipeline_components(src_dir: str | os.PathLike) -> list[str]:
    """The components ``model_index.json`` of ``src_dir`` names (``[library, class]`` with both set), each a
    subfolder of ``src_dir``. ``transformer`` must be one of them."""
    src = Path(src_dir)
    index_path = src / MODEL_INDEX
    if not index_path.is_file():
        _fail(f"{index_path} is missing; the source is not a Diffusers pipeline checkpoint")
    try:
        index = json.loads(index_path.read_text())
    except ValueError as exc:
        _fail(f"{index_path} is not valid JSON: {exc}")
    if not isinstance(index, dict):
        _fail(f"{index_path} is not a JSON object")
    components = []
    for name, value in index.items():
        if name.startswith("_") or not (isinstance(value, list) and len(value) == 2):
            continue
        if value[0] is None or value[1] is None:
            continue
        if name in ("", ".", "..") or Path(name).name != name:
            _fail(f"{index_path} names component {name!r}, which is not a subfolder name")
        if not (src / name).is_dir():
            _fail(f"{index_path} names component {name!r}, but {src / name} is not a directory")
        components.append(name)
    if TRANSFORMER_SUBFOLDER not in components:
        _fail(f"{index_path} does not name a {TRANSFORMER_SUBFOLDER!r} component")
    return sorted(components)


def _parameter_module_to_checkpoint_weight(module: str) -> str | None:
    """The Diffusers weight name of a training-model module (``model.language_model.layers.0.self_attn.q_proj_moe_gen``
    -> ``layers.0.self_attn.add_q_proj.weight``), or None when it is not a generation-tower module."""
    training = names.parameter_to_training_name(module + ".weight")
    return None if training is None else names.training_to_checkpoint_name(training)


def _adapter_targets(
    config: Mapping, modules: Mapping[str, tuple[int, int]], shapes: Mapping[str, tuple[tuple[int, ...], str]]
) -> dict[str, str]:
    """The Diffusers weight each adapter module merges into, checked against the source. ``modules`` maps each
    adapter module (training-model name) to the ``(out, in)`` shape its ``lora_B @ lora_A`` has."""
    target_modules = config["target_modules"]
    exclude_modules = config.get("exclude_modules")
    targets: dict[str, str] = {}
    seen: set[str] = set()
    for module, got in modules.items():
        weight_name = _parameter_module_to_checkpoint_weight(module)
        if weight_name is None:
            _fail(
                f"adapter module {module!r} is not a generation-tower module; only generation-tower LoRA adapters "
                "can be merged into the served transformer"
            )
        if weight_name not in shapes:
            _fail(f"adapter module {module!r} merges into {weight_name!r}, which the source transformer does not hold")
        if _is_set(exclude_modules) and _matches(exclude_modules, module):
            _fail(f"adapter module {module!r} is excluded by exclude_modules={exclude_modules!r}")
        shape, dtype = shapes[weight_name]
        if len(shape) != 2 or dtype not in _LINEAR_DTYPES:
            _fail(f"{weight_name!r} is a {dtype} tensor of shape {shape}, not a linear weight")
        if tuple(got) != (shape[0], shape[1]):
            _fail(f"adapter module {module!r} merges to {tuple(got)} but {weight_name!r} is {tuple(shape)}")
        if weight_name in seen:
            _fail(f"two adapter modules merge into {weight_name!r}")
        seen.add(weight_name)
        targets[module] = weight_name

    # PEFT wraps every module target_modules selects, so a complete adapter carries a pair for each generation-tower
    # module the selection names. With layers_to_transform the selection also depends on the layer index.
    if not _is_set(config.get("layers_to_transform")):
        missing = []
        for weight_name, (shape, _) in sorted(shapes.items()):
            if not weight_name.endswith(".weight") or len(shape) != 2:
                continue
            parameter = names.checkpoint_to_parameter_name(weight_name)
            if parameter is None:
                continue
            module = parameter[: -len(".weight")]
            if not _matches(target_modules, module):
                continue
            if _is_set(exclude_modules) and _matches(exclude_modules, module):
                continue
            if weight_name not in seen:
                missing.append(module)
        if missing:
            _fail(
                f"target_modules={target_modules!r} selects {len(missing)} generation-tower modules the adapter has "
                f"no factors for, starting with {missing[:5]}"
            )
    return targets


def _tower_targets(
    tower_shapes: Mapping[str, tuple[int, ...]], shapes: Mapping[str, tuple[tuple[int, ...], str]]
) -> dict[str, str]:
    """The Diffusers name each trained tower parameter is written under, checked against the source."""
    targets: dict[str, str] = {}
    seen: set[str] = set()
    for parameter, got in tower_shapes.items():
        training = names.parameter_to_training_name(parameter)
        checkpoint = None if training is None else names.training_to_checkpoint_name(training)
        if checkpoint is None:
            _fail(f"{parameter!r} is not a generation-tower parameter of the training model")
        if checkpoint not in shapes:
            _fail(f"{parameter!r} is {checkpoint!r} in Diffusers names, which the source transformer does not hold")
        shape, _ = shapes[checkpoint]
        if tuple(got) != tuple(shape):
            _fail(f"{parameter!r} has shape {tuple(got)} but {checkpoint!r} is {tuple(shape)}")
        if checkpoint in seen:
            _fail(f"two parameters write {checkpoint!r}")
        seen.add(checkpoint)
        targets[parameter] = checkpoint
    return targets


def _tower_replacements(
    tower_tensors: Mapping[str, torch.Tensor], shapes: Mapping[str, tuple[tuple[int, ...], str]]
) -> dict[str, torch.Tensor]:
    """The trained tensors keyed by their Diffusers name, checked against the source."""
    for parameter, tensor in tower_tensors.items():
        if not isinstance(tensor, torch.Tensor):
            _fail(f"{parameter!r} is not a floating-point tensor")
    targets = _tower_targets({name: tuple(tensor.shape) for name, tensor in tower_tensors.items()}, shapes)
    for parameter, tensor in tower_tensors.items():
        if not tensor.is_floating_point():
            _fail(f"{parameter!r} is not a floating-point tensor")
    return {targets[name]: tensor for name, tensor in tower_tensors.items()}


def _source_shapes(src: Path) -> tuple[list[str], dict[str, str], dict[str, tuple[tuple[int, ...], str]]]:
    """The source's components (other than the transformer), transformer weight map and tensor shapes."""
    transformer_dir = src / TRANSFORMER_SUBFOLDER
    if not (transformer_dir / TRANSFORMER_CONFIG).is_file():
        _fail(f"{transformer_dir / TRANSFORMER_CONFIG} is missing; the source is not a Diffusers-layout checkpoint")
    components = [name for name in pipeline_components(src) if name != TRANSFORMER_SUBFOLDER]
    try:
        weight_map = _transformer_shards(transformer_dir)
    except ValueError as exc:
        _fail(str(exc))
    return components, weight_map, _tensor_shapes(transformer_dir, weight_map)


def _lora_config(config: Mapping) -> dict:
    """``config`` with sets made sorted lists, as ``adapter_config.json`` stores them, checked for the merge."""
    config = {key: sorted(value) if isinstance(value, (set, frozenset)) else value for key, value in config.items()}
    try:
        check_lora_config(config)
    except ValueError as exc:
        _fail(str(exc))
    return config


def check_model_dir(
    src_dir: str | os.PathLike,
    *,
    lora_config: Mapping | None = None,
    adapter_modules: Mapping[str, tuple[int, int]] | None = None,
    tower_shapes: Mapping[str, tuple[int, ...]] | None = None,
) -> None:
    """Whether :func:`write_model_dir` can write the model directory of a job, decided before the job trains:
    raises the ``ValueError`` the write would raise, and writes nothing.

    A LoRA job gives its adapter config (``lora_config``, as PEFT holds it) and its adapter modules with the
    ``(out, in)`` shape each merges to (``adapter_modules``, training-model names); a full fine-tune gives the shape
    of each trained generation-tower parameter (``tower_shapes``)."""
    if (lora_config is None) != (adapter_modules is None):
        _fail("give lora_config and adapter_modules together")
    if lora_config is not None and tower_shapes is not None:
        _fail("give a LoRA adapter or tower shapes, not both")
    _, _, shapes = _source_shapes(Path(src_dir))
    if lora_config is not None:
        config = _lora_config(lora_config)
        if not adapter_modules:
            _fail("the adapter has no LoRA modules")
        for module in adapter_modules:
            if not _matches(config["target_modules"], module):
                _fail(
                    f"module {module!r} is in the adapter but not selected by"
                    f" target_modules={config['target_modules']!r}"
                )
        _adapter_targets(config, adapter_modules, shapes)
    elif tower_shapes is not None:
        _tower_targets(tower_shapes, shapes)


def _check_paths(src: Path, out: Path, others: list[Path]) -> None:
    resolved_out = out.resolve()
    for other in (src, *others):
        other = other.resolve()
        if resolved_out == other or other in resolved_out.parents or resolved_out in other.parents:
            _fail(f"the output directory {out} overlaps {other}")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        _fail(f"the output directory {out} already exists and is not empty")


def _provenance(
    kind: str,
    trained: list[str],
    total: int,
    components: list[str],
    lora: Mapping | None,
    notes: Sequence[str],
) -> dict:
    """What the model directory's ``provenance.json`` records: which tensors are trained and which are the source's."""
    sources = ", ".join([MODEL_INDEX, f"{TRANSFORMER_SUBFOLDER}/{TRANSFORMER_CONFIG}", *(f"{c}/" for c in components)])
    others = total - len(trained)
    if kind == "lora_merge":
        assert lora is not None, "a lora_merge directory records its adapter config"
        what = (
            f"the LoRA adapter (r={lora['r']}, lora_alpha={lora['lora_alpha']}) merged into {len(trained)} of {total} "
            "transformer tensors"
        )
    elif kind == "tower_tensors":
        what = f"{len(trained)} of {total} transformer tensors are the trained generation tower"
    else:
        what = f"none of the {total} transformer tensors is trained"
    record = {
        "format_version": 1,
        "summary": f"{what}; the other {others} transformer tensors and {sources} are the source checkpoint's",
        "trained": {"kind": kind, "transformer_tensors": sorted(trained)},
        "from_source": {
            "files": [MODEL_INDEX, f"{TRANSFORMER_SUBFOLDER}/{TRANSFORMER_CONFIG}"],
            "components": list(components),
            "transformer_tensor_count": others,
        },
        "notes": list(notes),
    }
    if lora is not None:
        record["lora"] = lora
    return record


def write_model_dir(
    src_dir: str | os.PathLike,
    out_dir: str | os.PathLike,
    *,
    adapter_dir: str | os.PathLike | None = None,
    tower_tensors: Mapping[str, torch.Tensor] | None = None,
    notes: Sequence[str] = (),
) -> None:
    """Write the servable Diffusers model directory ``out_dir`` from the Cosmos3 checkpoint ``src_dir`` and either
    a LoRA adapter (``adapter_dir``) or the trained generation-tower tensors (``tower_tensors``). ``out_dir`` must be
    absent or empty. ``notes`` (what the caller knows about the training, in words) go into ``provenance.json``.
    Raises ``ValueError`` when the source, the adapter or a tensor does not fit."""
    if adapter_dir is not None and tower_tensors is not None:
        _fail("give adapter_dir or tower_tensors, not both")
    src, out = Path(src_dir), Path(out_dir)
    components, weight_map, shapes = _source_shapes(src)
    _check_paths(src, out, [] if adapter_dir is None else [Path(adapter_dir)])
    transformer_dir = src / TRANSFORMER_SUBFOLDER

    merges: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    replacements: dict[str, torch.Tensor] = {}
    scale = 1.0
    lora = None
    kind = "none"
    if adapter_dir is not None:
        try:
            adapter = read_lora_adapter(adapter_dir)
        except ValueError as exc:
            _fail(str(exc))
        modules = {module: (b.shape[0], a.shape[1]) for module, (a, b) in adapter.factors.items()}
        targets = _adapter_targets(adapter.config, modules, shapes)
        merges = {targets[module]: factors for module, factors in adapter.factors.items()}
        scale = adapter.scale
        kind = "lora_merge"
        lora = {
            "r": adapter.rank,
            "lora_alpha": adapter.config["lora_alpha"],
            "scale": scale,
            "use_rslora": adapter.config.get("use_rslora") is True,
            "target_modules": adapter.config["target_modules"],
        }
    elif tower_tensors is not None:
        replacements = _tower_replacements(tower_tensors, shapes)
        kind = "tower_tensors"
    provenance = _provenance(kind, [*merges, *replacements], len(shapes), components, lora, notes)

    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        shutil.copyfile(src / MODEL_INDEX, staging / MODEL_INDEX)
        for name in components:
            shutil.copytree(src / name, staging / name, copy_function=shutil.copyfile)
        staged_transformer = staging / TRANSFORMER_SUBFOLDER
        staged_transformer.mkdir()
        shutil.copyfile(transformer_dir / TRANSFORMER_CONFIG, staged_transformer / TRANSFORMER_CONFIG)
        total_size = 0
        for filename in sorted(set(weight_map.values())):
            with safe_open(str(transformer_dir / filename), framework="pt", device="cpu") as handle:
                metadata = handle.metadata()
                tensors = {}
                for name in handle.keys():
                    tensor = handle.get_tensor(name)
                    if name in merges:
                        lora_a, lora_b = merges[name]
                        tensor = merge_lora_weight(tensor, lora_a, lora_b, scale)
                    elif name in replacements:
                        tensor = replacements[name].detach().to(device="cpu", dtype=tensor.dtype)
                    tensors[name] = tensor.contiguous()
                    total_size += tensor.numel() * tensor.element_size()
            save_file(tensors, str(staged_transformer / filename), metadata=metadata if metadata else {"format": "pt"})
            del tensors
        if (transformer_dir / TRANSFORMER_INDEX).is_file():
            _write_index(staged_transformer / TRANSFORMER_INDEX, weight_map, total_size)
        (staging / PROVENANCE).write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
        umask = os.umask(0)
        os.umask(umask)
        staging.chmod(0o777 & ~umask)
        if out.exists():
            out.rmdir()
        os.replace(staging, out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
