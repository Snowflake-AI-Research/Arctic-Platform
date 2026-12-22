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

import subprocess
import sys
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

from arctic_platform.common.request_models import ForwardBackwardMeta
from arctic_platform.common.request_models import ForwardBackwardProcessing
from arctic_platform.common.request_models import validate_balance_batch
from arctic_platform.common.request_models import validate_forward_backward_request

ZORRO_META = {
    "zorro_train_enable": True,
    "rollout_n": 2,
    "max_prompt_len": 4,
    "max_response_len": 8,
    "max_token_len_per_gpu": 4096,
}


def _request(meta, loss_fn="grpo", meta_key="meta"):
    return {"batch": {"input_ids": torch.zeros(2, 3)}, meta_key: meta, "processing": {"loss_fn": loss_fn}}


@pytest.mark.parametrize("value", [0, 1, "false", torch.tensor(False)])
def test_balance_batch_rejects_non_booleans(value):
    # Each would otherwise read as "not false" and balance a caller that meant to opt out.
    with pytest.raises(ValidationError, match="balance_batch"):
        ForwardBackwardMeta(balance_batch=value)


@pytest.mark.parametrize("value", [0, 1, "false", torch.tensor(False)])
def test_validate_balance_batch_rejects_non_booleans(value):
    with pytest.raises(ValueError, match=r"context\.balance_batch must be a boolean or null"):
        validate_balance_batch(value, "context.balance_batch")


@pytest.mark.parametrize("value", [True, False, None])
def test_validate_balance_batch_returns_booleans_and_none_unchanged(value):
    assert validate_balance_batch(value) is value


@pytest.mark.parametrize("meta", [{}, {"balance_batch": None}, {"balance_batch": True}, {"balance_batch": False}])
def test_balance_batch_accepts_booleans_none_and_missing(meta):
    assert ForwardBackwardMeta.model_validate(meta).model_dump(exclude_unset=True) == meta


@pytest.mark.parametrize("rows", [[1.0], ["1"], [True]])
def test_post_output_rows_are_strict_ints(rows):
    assert ForwardBackwardProcessing(loss_fn="grpo", post_output_rows=[0, 3]).post_output_rows == [0, 3]
    with pytest.raises(ValidationError, match="post_output_rows"):
        ForwardBackwardProcessing(loss_fn="grpo", post_output_rows=rows)


@pytest.mark.parametrize("processing", [{}, {"loss_fn": None}, {"post": ["compute_logprobs"]}, None])
def test_forward_backward_requires_loss_fn(processing):
    request = {"meta": {}} if processing is None else {"meta": {}, "processing": processing}
    with pytest.raises(ValidationError, match="processing"):
        validate_forward_backward_request(request)


def test_zorro_requires_prompt_len_and_splitter_keys_when_balancing():
    assert ForwardBackwardMeta.model_validate(ZORRO_META).zorro_train_enable is True
    with pytest.raises(ValidationError, match=r"ZoRRo meta is missing max_prompt_len \[type"):
        ForwardBackwardMeta(zorro_train_enable=True, balance_batch=False)
    with pytest.raises(
        ValidationError,
        match="missing max_prompt_len, max_response_len, max_token_len_per_gpu, rollout_n or zorro_train_max_rollouts",
    ):
        ForwardBackwardMeta(zorro_train_enable=True)
    # Arrival order skips the ZoRRo splitter, so only the pipeline's key is required.
    ForwardBackwardMeta(zorro_train_enable=True, balance_batch=False, max_prompt_len=4)
    ForwardBackwardMeta(**{**ZORRO_META, "rollout_n": None, "zorro_train_max_rollouts": 2})
    with pytest.raises(ValidationError, match="zorro_train_enable"):
        ForwardBackwardMeta(**{**ZORRO_META, "zorro_train_enable": 1})


@pytest.mark.parametrize("meta_key", ["meta", "context"])
def test_request_is_returned_unchanged(meta_key):
    # Undeclared keys, tensors, and legacy balancer keys pass through; the wire shape is the caller's.
    group_ids = torch.tensor([0, 0, 1, 1])
    meta = {**ZORRO_META, "balance_batch": True, "prompt_group_ids": group_ids, "load_balancer": True}
    request = _request(meta, meta_key=meta_key)
    assert validate_forward_backward_request(request) is request
    dumped = ForwardBackwardMeta.model_validate(meta).model_dump(exclude_unset=True)
    assert dumped.pop("prompt_group_ids") is group_ids
    assert dumped == {key: value for key, value in meta.items() if key != "prompt_group_ids"}
    with pytest.raises(ValidationError, match="balance_batch"):
        validate_forward_backward_request(_request({"balance_batch": 0}, meta_key=meta_key))


def test_module_does_not_import_torch():
    # A service dispatcher imports this without the training stack.
    code = "import sys, arctic_platform.common.request_models; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).parents[2])
