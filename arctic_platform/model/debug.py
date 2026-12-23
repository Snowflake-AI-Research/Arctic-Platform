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
"""Training debug configuration and determinism helpers."""

from arctic_platform.model.implementations.debug.config import fault_dump_enabled
from arctic_platform.model.implementations.debug.config import gradient_norms_per_param
from arctic_platform.model.implementations.debug.config import gradient_sample_max_numel
from arctic_platform.model.implementations.debug.config import nccl_debug_enabled
from arctic_platform.model.implementations.debug.config import router_tokens_per_expert
from arctic_platform.model.implementations.debug.config import training_debug_config
from arctic_platform.model.implementations.debug.config import weight_sync_trace_enabled
from arctic_platform.model.implementations.debug.config import without_training_debug_options
from arctic_platform.model.implementations.debug.determinism import CHECKPOINT_PRESERVE_RNG_STATE
from arctic_platform.model.implementations.debug.determinism import CUBLAS_WORKSPACE
from arctic_platform.model.implementations.debug.determinism import DEFAULT_SEED
from arctic_platform.model.implementations.debug.determinism import FLASH_ATTENTION_DETERMINISTIC_ENV
from arctic_platform.model.implementations.debug.determinism import FLASH_ATTENTION_DETERMINISTIC_MUST_COMPLY_ENV
from arctic_platform.model.implementations.debug.determinism import configure_full_determinism
from arctic_platform.model.implementations.debug.determinism import determinism_worker_env
from arctic_platform.model.implementations.debug.determinism import flash_attention_determinism_must_comply
from arctic_platform.model.implementations.debug.determinism import flash_attention_determinism_requested
from arctic_platform.model.implementations.debug.determinism import full_determinism_enabled
from arctic_platform.model.implementations.debug.determinism import full_determinism_must_comply
from arctic_platform.model.implementations.debug.determinism import maybe_partial_determinism_support
from arctic_platform.model.implementations.debug.determinism import resolve_flash_attention_determinism
from arctic_platform.model.implementations.debug.determinism import resolve_seed
from arctic_platform.model.implementations.debug.determinism import withdraw_unsupported_flash_attention_determinism
from arctic_platform.model.implementations.debug.gradients import gradient_sample_metrics
from arctic_platform.model.implementations.debug.gradients import per_parameter_gradient_norm_metrics
from arctic_platform.model.implementations.debug.memory import cuda_memory_snapshot
from arctic_platform.model.implementations.debug.memory import current_host_rss_bytes
from arctic_platform.model.implementations.debug.memory import local_peak_memory
from arctic_platform.model.implementations.debug.memory import peak_memory_across_ranks
from arctic_platform.model.implementations.debug.memory import step_peak_memory_enabled
from arctic_platform.model.implementations.debug.memory import training_memory_telemetry_enabled
from arctic_platform.model.implementations.debug.memory_diagnostics import MemoryDiagnosticsConfig
from arctic_platform.model.implementations.debug.memory_diagnostics import MemoryDiagnosticsMixin
from arctic_platform.model.implementations.debug.memory_diagnostics import memory_diagnostics_config
from arctic_platform.model.implementations.debug.precision import MATMUL_PRECISIONS
from arctic_platform.model.implementations.debug.precision import configure_fp32_precision
from arctic_platform.model.implementations.debug.precision import configure_matmul_precision
from arctic_platform.model.implementations.debug.precision import fp32_precision_enabled
from arctic_platform.model.implementations.debug.step_diagnostics import StepSkip
from arctic_platform.model.implementations.debug.step_diagnostics import StepSkipDiagnostics
from arctic_platform.model.implementations.debug.step_diagnostics import step_skip_metrics
from arctic_platform.model.implementations.debug.training_diagnostics import configure_activation_inventory
from arctic_platform.model.implementations.debug.training_diagnostics import configure_moe_imbalance
from arctic_platform.model.implementations.debug.training_diagnostics import configure_zero_overflow_scan
from arctic_platform.model.implementations.debug.training_diagnostics import report_moe_imbalance
from arctic_platform.model.implementations.debug.training_diagnostics import reset_moe_imbalance

__all__ = [
    "gradient_sample_metrics",
    "per_parameter_gradient_norm_metrics",
    "current_host_rss_bytes",
    "cuda_memory_snapshot",
    "local_peak_memory",
    "peak_memory_across_ranks",
    "step_peak_memory_enabled",
    "training_memory_telemetry_enabled",
    "MemoryDiagnosticsConfig",
    "MemoryDiagnosticsMixin",
    "memory_diagnostics_config",
    "fault_dump_enabled",
    "nccl_debug_enabled",
    "configure_activation_inventory",
    "configure_moe_imbalance",
    "configure_zero_overflow_scan",
    "report_moe_imbalance",
    "reset_moe_imbalance",
    "StepSkip",
    "StepSkipDiagnostics",
    "step_skip_metrics",
    "CHECKPOINT_PRESERVE_RNG_STATE",
    "CUBLAS_WORKSPACE",
    "DEFAULT_SEED",
    "FLASH_ATTENTION_DETERMINISTIC_ENV",
    "FLASH_ATTENTION_DETERMINISTIC_MUST_COMPLY_ENV",
    "MATMUL_PRECISIONS",
    "configure_fp32_precision",
    "configure_full_determinism",
    "configure_matmul_precision",
    "determinism_worker_env",
    "flash_attention_determinism_must_comply",
    "flash_attention_determinism_requested",
    "fp32_precision_enabled",
    "full_determinism_enabled",
    "full_determinism_must_comply",
    "gradient_norms_per_param",
    "gradient_sample_max_numel",
    "maybe_partial_determinism_support",
    "resolve_flash_attention_determinism",
    "resolve_seed",
    "router_tokens_per_expert",
    "training_debug_config",
    "weight_sync_trace_enabled",
    "withdraw_unsupported_flash_attention_determinism",
    "without_training_debug_options",
]
