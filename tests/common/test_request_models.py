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
from arctic_platform.common.request_models import ForwardMeta
from arctic_platform.common.request_models import ForwardProcessing
from arctic_platform.common.request_models import validate_balance_batch
from arctic_platform.common.request_models import validate_forward_backward_request
from arctic_platform.common.request_models import validate_forward_request
from arctic_platform.common.request_models import validate_meta_places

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


@pytest.mark.parametrize("meta_key", ["meta", "context"])
def test_forward_request_shares_the_meta_rules_and_makes_processing_optional(meta_key):
    for processing in (None, {}, {"post": ["compute_logprobs"], "loss_fn": None}, {"loss_fn": "grpo"}):
        request = {"batch": {"input_ids": torch.zeros(2, 3)}, meta_key: {"balance_batch": False}}
        if processing is not None:
            request["processing"] = processing
        assert validate_forward_request(request) is request
    with pytest.raises(ValidationError, match="balance_batch"):
        validate_forward_request({meta_key: {"balance_batch": 0}})
    with pytest.raises(ValidationError, match="ZoRRo meta is missing"):
        validate_forward_request({meta_key: {"zorro_train_enable": True}})
    assert ForwardMeta.model_validate(ZORRO_META).zorro_train_enable is True


@pytest.mark.parametrize(
    "processing, match",
    [
        ({"loss_fn": 1}, "loss_fn"),
        ({"post_output_rows": [0]}, "post_output_rows is only supported by forward/backward"),
        ("not a dict", "processing"),
    ],
)
def test_forward_processing_rejections(processing, match):
    with pytest.raises(ValidationError, match=match):
        validate_forward_request({"meta": {}, "processing": processing})
    assert ForwardProcessing.model_validate({"post": ["a"], "config": {}}).loss_fn is None


def test_forward_backward_processing_names_the_missing_loss():
    with pytest.raises(ValidationError, match=r"processing.loss_fn is required"):
        ForwardBackwardProcessing.model_validate({"post": []})
    with pytest.raises(ValidationError, match=r"processing.loss_fn must not be null"):
        ForwardBackwardProcessing.model_validate({"loss_fn": None})


def test_meta_places_name_the_place_that_sent_a_bad_value():
    # A valid top-level value wins over the context's, but the bad context value is still refused where it was sent.
    with pytest.raises(ValueError, match=r"^context\.balance_batch: .*got int 0"):
        validate_meta_places({"": {"balance_batch": True}, "context": {"balance_batch": 0}})
    with pytest.raises(ValueError, match=r"^balance_batch: .*got str 'false'"):
        validate_meta_places({"": {"balance_batch": "false"}, "context": {"balance_batch": False}})
    with pytest.raises(ValueError, match=r"^context\.balance_batch: "):
        validate_meta_places({"": {}, "context": {"balance_batch": torch.tensor(False)}})


def test_meta_places_merge_first_non_null_and_check_zorro_over_the_merge():
    flat = {"zorro_train_enable": True, "max_prompt_len": 4, "balance_batch": None}
    context = {key: value for key, value in ZORRO_META.items() if key not in flat} | {"balance_batch": True}
    merged = validate_meta_places({"": flat, "context": context})
    assert merged.balance_batch is True and merged.max_prompt_len == 4 and merged.max_response_len == 8
    # The keys are only in the context here, so the context alone would not pass the ZoRRo rule, but the merge does.
    with pytest.raises(ValueError, match="ZoRRo meta is missing"):
        validate_meta_places({"": {"zorro_train_enable": True}, "context": {"max_prompt_len": 4}})
    assert (
        validate_meta_places({"": {"balance_batch": False}, "context": {"balance_batch": True}}).balance_batch is False
    )
    assert validate_meta_places({"": {}, "context": {}}, ForwardMeta).balance_batch is None


def test_module_does_not_import_torch():
    # A service dispatcher imports this without the training stack.
    code = "import sys, arctic_platform.common.request_models; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).parents[2])
