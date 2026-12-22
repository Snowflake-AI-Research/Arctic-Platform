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
"""``split_dict`` must return one shard per DP rank for any batch size ``B >= n``."""

from __future__ import annotations

import pytest
import torch

from arctic_platform.common.utils.batch import _split_batch
from arctic_platform.common.utils.batch import dp_sp_world_size
from arctic_platform.common.utils.batch import split_dict
from arctic_platform.common.utils.batch import unpack_batch
from arctic_platform.common.utils.server_models import JobConfig
from arctic_platform.common.utils.server_models import sp_size_from_job_config
from arctic_platform.testing_utils import TestCasePlus
from arctic_platform.testing_utils import torch_assert_equal


class TestSplitDictRemainder(TestCasePlus):
    def test_tensor_split_returns_one_shard_per_rank(self):
        # torch.chunk(B, n) can return fewer than n tensors (B=6 n=4 → 3 chunks).
        for batch_size, num_chunks in ((6, 4), (5, 4), (9, 4), (13, 8), (4, 4), (7, 4)):
            ids = torch.arange(batch_size * 3).view(batch_size, 3)
            shards = split_dict({"input_ids": ids}, num_chunks)
            self.assertEqual(len(shards), num_chunks, msg=f"B={batch_size} n={num_chunks}")
            rows = [int(s["input_ids"].shape[0]) for s in shards]
            self.assertEqual(sum(rows), batch_size, msg=f"B={batch_size} n={num_chunks} rows={rows}")
            torch_assert_equal(torch.cat([s["input_ids"] for s in shards], dim=0), ids)

    def test_batch_smaller_than_ranks_is_rejected(self):
        ids = torch.arange(6).view(3, 2)
        with self.assertRaises(ValueError):
            split_dict({"input_ids": ids}, 4)

    def test_rollout_is_weights_in_batch_is_dp_sharded(self):
        weights = torch.arange(4, dtype=torch.float32)
        envelope = {
            "batch": {
                "input_ids": torch.arange(8).view(4, 2),
                "attention_mask": torch.ones(4, 2, dtype=torch.long),
                "rollout_is_weights": weights,
            },
            "meta": {"balance_batch": False},
            "processing": {"loss_fn": "verl_grpo"},
        }
        shards, _ = _split_batch(envelope, num_workers=2)
        self.assertEqual(shards[0]["batch"]["rollout_is_weights"].tolist(), [0.0, 1.0])
        self.assertEqual(shards[1]["batch"]["rollout_is_weights"].tolist(), [2.0, 3.0])

    def test_batch_dim_keys_in_meta_are_promoted_and_sharded(self):
        weights = torch.arange(4, dtype=torch.float32)
        advantages = torch.arange(8, dtype=torch.float32).view(4, 2)
        envelope = {
            "batch": {
                "input_ids": torch.arange(8).view(4, 2),
                "attention_mask": torch.ones(4, 2, dtype=torch.long),
            },
            "meta": {
                "rollout_is_weights": weights,
                "advantages": advantages,
                "dp_size": 2,
                "balance_batch": False,
            },
            "processing": {"loss_fn": "ap_grpo"},
        }
        shards, _ = _split_batch(envelope, num_workers=2)
        self.assertNotIn("rollout_is_weights", shards[0]["meta"])
        self.assertNotIn("advantages", shards[0]["meta"])
        self.assertEqual(shards[0]["meta"]["dp_size"], 2)
        self.assertEqual(shards[0]["batch"]["rollout_is_weights"].tolist(), [0.0, 1.0])
        self.assertEqual(shards[1]["batch"]["rollout_is_weights"].tolist(), [2.0, 3.0])
        self.assertEqual(shards[0]["batch"]["advantages"].tolist(), [[0.0, 1.0], [2.0, 3.0]])

    def test_sample_length_balance_pairs_a_long_row_with_a_short_one(self):
        mask = torch.tensor(
            [[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0]],
            dtype=torch.long,
        )
        envelope = {
            "batch": {"input_ids": torch.arange(32).view(4, 8), "attention_mask": mask},
            "meta": {},
            "processing": {"loss_fn": "verl_grpo"},
        }
        shards, reorder = _split_batch(envelope, num_workers=2)
        self.assertEqual(reorder, [0, 3, 1, 2])
        self.assertEqual(shards[0]["batch"]["input_ids"][:, 0].tolist(), [0, 24])
        self.assertEqual(shards[1]["batch"]["input_ids"][:, 0].tolist(), [8, 16])

    def test_none_rollout_is_weights_stays_in_meta(self):
        """SkyRL overlay sends rollout_is_weights=None; promoting it 500s the worker."""
        envelope = {
            "batch": {
                "input_ids": torch.arange(8).view(4, 2),
                "attention_mask": torch.ones(4, 2, dtype=torch.long),
            },
            "meta": {"rollout_is_weights": None, "dp_size": 1, "temperature": 1.0},
            "processing": {"post": ["compute_logprobs"], "loss_fn": None},
        }
        _, batch_data, meta_data, _ = unpack_batch(envelope)
        self.assertNotIn("rollout_is_weights", batch_data)
        self.assertIsNone(meta_data["rollout_is_weights"])
        shards, _ = _split_batch(envelope, num_workers=2)
        self.assertNotIn("rollout_is_weights", shards[0]["batch"])
        self.assertIsNone(shards[0]["meta"]["rollout_is_weights"])
        self.assertNotIn("temperature", shards[0]["batch"])
        self.assertEqual(shards[0]["meta"]["temperature"], 1.0)
        for _k, v in shards[0]["batch"].items():
            getattr(v, "shape")

    def test_cortex_context_batch_dim_keys_land_in_batch(self):
        advantages = torch.arange(8, dtype=torch.float32).view(4, 2)
        loss_mask = torch.ones(4, 2, dtype=torch.bool)
        envelope = {
            "kwargs": {
                "input_ids": torch.arange(8).view(4, 2),
                "attention_mask": torch.ones(4, 2, dtype=torch.long),
            },
            "context": {
                "advantages": advantages,
                "loss_mask": loss_mask,
                "prompt_group_ids": torch.tensor([7, 7, 8, 8]),
                "max_prompt_len": 3,
                "balance_batch": False,
            },
            "processing": {"loss_fn": "ap_grpo"},
        }
        _, batch_data, meta_data, _ = unpack_batch(envelope)
        self.assertIn("advantages", batch_data)
        self.assertIn("loss_mask", batch_data)
        self.assertIn("prompt_group_ids", batch_data)
        self.assertEqual(meta_data, {"max_prompt_len": 3, "balance_batch": False})
        shards, _ = _split_batch(envelope, num_workers=2)
        self.assertEqual(shards[0]["batch"]["prompt_group_ids"].tolist(), [7, 7])
        self.assertEqual(shards[1]["batch"]["prompt_group_ids"].tolist(), [8, 8])
        self.assertEqual(shards[0]["meta"], {"max_prompt_len": 3, "balance_batch": False, "dp_size": 2})

    def test_zero_dim_temperature_replicates_across_dp(self):
        envelope = {
            "batch": {
                "input_ids": torch.arange(8).view(4, 2),
                "attention_mask": torch.ones(4, 2, dtype=torch.long),
            },
            "meta": {"temperature": torch.tensor(1.5), "calculate_entropy": True},
            "processing": {"loss_fn": "verl_grpo"},
        }
        shards, _ = _split_batch(envelope, num_workers=2)
        for shard in shards:
            self.assertNotIn("temperature", shard["batch"])
            self.assertNotIn("calculate_entropy", shard["batch"])
            self.assertEqual(float(shard["meta"]["temperature"]), 1.5)
            self.assertTrue(shard["meta"]["calculate_entropy"])

    def test_list_batch_promotes_aligned_labels_and_keeps_scalars_on_meta(self):
        envelope = {
            "batch": [
                {"input_ids": torch.arange(2).view(1, 2)},
                {"input_ids": torch.arange(2, 4).view(1, 2)},
            ],
            "meta": {
                "labels": [torch.tensor([[1, -100]]), torch.tensor([[3, -100]])],
                "temperature": 0.7,
            },
            "processing": {"loss_fn": "ap_grpo"},
        }
        _, batch_data, meta_data, _ = unpack_batch(envelope)
        self.assertNotIn("labels", meta_data)
        self.assertNotIn("temperature", batch_data[0])
        self.assertEqual(meta_data["temperature"], 0.7)
        self.assertEqual(batch_data[0]["labels"].tolist(), [[1, -100]])

    def test_list_batch_raises_on_shared_meta_labels_tensor(self):
        envelope = {
            "batch": [
                {"input_ids": torch.arange(2).view(1, 2)},
                {"input_ids": torch.arange(2, 4).view(1, 2)},
            ],
            "meta": {"labels": torch.arange(4).view(2, 2)},
            "processing": {"loss_fn": "ap_grpo"},
        }
        with self.assertRaises(ValueError) as ctx:
            unpack_batch(envelope)
        self.assertIn("list-shaped batch", str(ctx.exception))


class TestDpSizeDividesBySp(TestCasePlus):
    def _envelope(self):
        return {
            "batch": {
                "input_ids": torch.arange(16).view(8, 2),
                "attention_mask": torch.ones(8, 2, dtype=torch.long),
            },
            "meta": {},
            "processing": {"loss_fn": "ap_grpo"},
        }

    def test_dp_sp_world_size(self):
        self.assertEqual(dp_sp_world_size(8, 1), 8)
        self.assertEqual(dp_sp_world_size(8, 2), 4)
        with self.assertRaises(ValueError):
            dp_sp_world_size(8, 3)

    def test_split_rejects_sp_greater_than_one(self):
        with self.assertRaises(ValueError) as ctx:
            _split_batch(self._envelope(), num_workers=8, sp_size=2)
        self.assertIn("sequence-parallel data-plane is not implemented", str(ctx.exception))

    def test_split_rejects_sp_that_does_not_divide_workers(self):
        with self.assertRaises(ValueError):
            _split_batch(self._envelope(), num_workers=8, sp_size=3)

    def test_cortex_context_return_fwd_batch_lands_on_shard_meta(self):
        envelope = {
            "kwargs": {
                "input_ids": torch.arange(8).view(4, 2),
                "attention_mask": torch.ones(4, 2, dtype=torch.long),
            },
            "context": {"return_fwd_batch": True},
            "processing": {"loss_fn": "grpo"},
        }
        shards, _ = _split_batch(envelope, num_workers=2)
        self.assertTrue(shards[0]["meta"].get("return_fwd_batch"))
        self.assertTrue(shards[1]["meta"].get("return_fwd_batch"))

    def test_split_default_sp_is_world(self):
        shards, _ = _split_batch(self._envelope(), num_workers=8)
        self.assertEqual(shards[0]["meta"]["dp_size"], 8)

    def test_sp_size_from_verl_ds_config(self):
        self.assertEqual(sp_size_from_job_config({"ds_config": {"sequence_parallel_size": 2}}), 2)

    def test_sp_size_from_training_config(self):
        self.assertEqual(sp_size_from_job_config({"training_config": {"sp_size": 4}}), 4)

    def test_sp_size_from_worker_alias(self):
        job = JobConfig(model_name="m", ds_worker_config={"sp_size": 2})
        self.assertEqual(job.sp_size, 2)
        self.assertEqual(sp_size_from_job_config(job.model_dump()), 2)
        with self.assertRaises(ValueError):
            JobConfig(model_name="m", ds_worker_config={"sp_size": 2}, training_config={"sp_size": 4})
        for other in (
            {"ds_worker_config": {"sp_size": 2, "sequence_parallel": 4}},
            {"ds_config": {"sequence_parallel_size": 4}},
        ):
            arguments = dict(model_name="m", ds_worker_config={"sp_size": 2})
            arguments.update(other)
            with self.assertRaises(ValueError):
                JobConfig(**arguments)

    def test_sp_size_unset_is_one(self):
        self.assertEqual(sp_size_from_job_config({}), 1)
        self.assertEqual(sp_size_from_job_config(None), 1)

    def test_sp_size_conflict_raises(self):
        with self.assertRaises(ValueError):
            sp_size_from_job_config(
                {
                    "training_config": {"sp_size": 2},
                    "ds_config": {"sequence_parallel_size": 4},
                }
            )

    def test_job_config_exposes_sp_size(self):
        job_config = JobConfig(model_name="m", ds_config={"sequence_parallel_size": 2})
        self.assertEqual(job_config.sp_size, 2)
        self.assertEqual(sp_size_from_job_config(job_config), 2)
        self.assertEqual(JobConfig(model_name="m").sp_size, 1)

    def test_job_config_validates_sp_size_at_construction(self):
        with self.assertRaises(ValueError):
            JobConfig(model_name="m", training_config={"sp_size": 0})
        with self.assertRaises(ValueError):
            JobConfig(
                model_name="m",
                training_config={"sp_size": 2},
                ds_config={"sequence_parallel_size": 4},
            )

    def test_reference_job_rejects_sp_before_worker_creation(self):
        for config in (
            dict(ds_worker_config=dict(sp_size=2)),
            dict(ds_config=dict(sequence_parallel_size=2)),
            dict(log_prob_config=dict(sequence_parallel_size=2)),
        ):
            with self.assertRaisesRegex(ValueError, "log_prob/reference jobs do not support sequence parallelism"):
                JobConfig(model_name="m", job_type="log_prob", **config)
        self.assertEqual(JobConfig(model_name="m", job_type="log_prob").sp_size, 1)

    def test_job_config_dump_keeps_client_wire_shape(self):
        # model_dump() is forwarded verbatim to workers; sp_size is derived, not a field.
        dumped = JobConfig(model_name="m", ds_config={"sequence_parallel_size": 2}).model_dump()
        self.assertNotIn("sp_size", dumped)
        self.assertEqual(sp_size_from_job_config(dumped), 2)

    def test_log_prob_job_ignores_training_ds_config_when_log_prob_declares_sp(self):
        job_config = JobConfig(
            model_name="m",
            job_type="log_prob",
            ds_config={"sequence_parallel_size": 2},
            log_prob_config={"sequence_parallel_size": 1},
        )
        self.assertEqual(job_config.sp_size, 1)

    def test_log_prob_job_falls_back_to_ds_config_when_log_prob_omits_sp(self):
        config = dict(model_name="m", job_type="log_prob", ds_config=dict(sequence_parallel_size=2))
        self.assertEqual(sp_size_from_job_config(config), 2)
        with self.assertRaisesRegex(ValueError, "log_prob/reference jobs do not support sequence parallelism"):
            JobConfig(**config)

    def test_training_job_ignores_log_prob_config_sp(self):
        job_config = JobConfig(
            model_name="m",
            job_type="training",
            ds_config={"sequence_parallel_size": 2},
            log_prob_config={"sequence_parallel_size": 4},
        )
        self.assertEqual(job_config.sp_size, 2)

    def test_parallelism_degree_rejects_bool_and_float(self):
        from arctic_platform.common.utils.server_models import resolve_parallelism_degree

        with self.assertRaises(ValueError):
            resolve_parallelism_degree(True, "sp_size")
        with self.assertRaises(ValueError):
            resolve_parallelism_degree(1.5, "sp_size")
        with self.assertRaises(ValueError):
            resolve_parallelism_degree("2", "sp_size")
        self.assertEqual(resolve_parallelism_degree(2, "sp_size"), 2)


class TestBagIsolation(TestCasePlus):
    def test_duplicate_key_on_batch_and_meta_raises(self):
        ids = torch.tensor([[1, 2]])
        with self.assertRaisesRegex(ValueError, "both batch and meta"):
            unpack_batch({"batch": {"input_ids": ids}, "meta": {"input_ids": ids}, "processing": {}})

    def test_scalar_on_batch_raises_at_any_shape(self):
        with self.assertRaisesRegex(ValueError, "forward scalars"):
            unpack_batch(
                {
                    "batch": {"input_ids": torch.tensor([[1, 2]]), "temperature": torch.ones(1, 2)},
                    "meta": {},
                    "processing": {},
                }
            )

    def test_cortex_keeps_equal_model_input_on_kwargs_and_scalar_on_context(self):
        ids = torch.tensor([[1, 2, 3]])
        _, batch_data, meta_data, _ = unpack_batch(
            {
                "kwargs": {"input_ids": ids.clone(), "temperature": 0.7},
                "context": {"input_ids": ids.clone(), "temperature": 0.7, "calculate_entropy": True},
            }
        )
        self.assertTrue(torch.equal(batch_data["input_ids"], ids))
        self.assertNotIn("input_ids", meta_data)
        self.assertNotIn("temperature", batch_data)
        self.assertEqual(meta_data["temperature"], 0.7)
        self.assertTrue(meta_data["calculate_entropy"])

    def test_cortex_disagreement_raises(self):
        with self.assertRaisesRegex(ValueError, "disagree"):
            unpack_batch(
                {
                    "kwargs": {"input_ids": torch.tensor([[1, 2]])},
                    "context": {"input_ids": torch.tensor([[1, 3]])},
                }
            )


def test_a_media_batch_is_not_cut_across_workers():
    import pytest

    from arctic_platform.common.packing import MediaBatchError

    batch = {
        "input_ids": torch.arange(8).view(4, 2),
        "attention_mask": torch.ones(4, 2, dtype=torch.long),
        "pixel_values": torch.zeros(6, 8),
        "image_grid_thw": torch.tensor([[1, 2, 3]]),
    }
    envelope = {"batch": batch, "meta": {"balance_batch": False}, "processing": {"loss_fn": "ap_grpo"}}
    with pytest.raises(MediaBatchError, match=r"media leaves \['image_grid_thw', 'pixel_values'\]"):
        _split_batch(envelope, num_workers=2)
    with pytest.raises(MediaBatchError):
        _split_batch({**envelope, "batch": [batch]}, num_workers=2)
    shards, _ = _split_batch(envelope, num_workers=1)
    torch_assert_equal(shards[0]["batch"]["pixel_values"], batch["pixel_values"])


def _two_image_rows():
    """Two rows of 4 tokens, one 1x2x2-patch image (one merged token at merge 2) per row, at tokens 1."""
    from arctic_platform.common.packing import IMAGE_TOKEN_TYPE

    input_ids = torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23]])
    token_types = torch.zeros_like(input_ids)
    token_types[:, 1] = IMAGE_TOKEN_TYPE
    pixels = torch.cat([torch.full((4, 3), 0.0), torch.full((4, 3), 1.0)])
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "mm_token_type_ids": token_types,
        "action_masks": [[1, 1, 1, 1], [0, 1, 1, 1]],
        "pixel_values": pixels,
        "image_grid_thw": torch.tensor([[1, 2, 2], [1, 2, 2]]),
        "image_row_ids": torch.tensor([0, 1]),
    }


def test_split_media_batch_gives_each_chunk_its_rows_images():
    """Two rows with one image each, cut into two microbatches: each gets its own row's pixels and grid, its row
    id renumbered to 0; the other leaves are cut as split_dict cuts them."""
    from arctic_platform.common.packing import QWEN_VL_MEDIA_SPEC
    from arctic_platform.common.utils.batch import split_media_batch

    first, second = split_media_batch(_two_image_rows(), 2, QWEN_VL_MEDIA_SPEC, 2)
    for chunk, row in ((first, 0), (second, 1)):
        assert chunk["input_ids"].tolist() == [_two_image_rows()["input_ids"][row].tolist()]
        assert chunk["action_masks"] == [_two_image_rows()["action_masks"][row]]
        assert chunk["pixel_values"].tolist() == [[float(row)] * 3] * 4
        assert chunk["image_grid_thw"].tolist() == [[1, 2, 2]]
        assert chunk["image_row_ids"].tolist() == [0]


def _worker_with_model_type(model_type):
    from types import SimpleNamespace

    from arctic_platform.common.deepspeed_worker import DeepSpeedWorker

    worker = object.__new__(DeepSpeedWorker.__ray_metadata__.modified_class)
    config = SimpleNamespace(model_type=model_type, vision_config=SimpleNamespace(spatial_merge_size=2))
    worker.engine = SimpleNamespace(module=SimpleNamespace(config=config))
    return worker


def test_gradient_accumulation_splits_a_media_batch_by_its_rows():
    worker = _worker_with_model_type("qwen4_exp")
    first, second = worker._split_for_gradient_accumulation(_two_image_rows(), 2)
    assert [chunk["image_row_ids"].tolist() for chunk in (first, second)] == [[0], [0]]
    assert [chunk["pixel_values"][0, 0].item() for chunk in (first, second)] == [0.0, 1.0]


def test_gradient_accumulation_refuses_media_a_model_has_no_spec_for():
    from arctic_platform.common.packing import MediaBatchError

    worker = _worker_with_model_type("llava")
    with pytest.raises(MediaBatchError, match="model_type 'llava' has no media spec"):
        worker._split_for_gradient_accumulation(_two_image_rows(), 2)
    # One microbatch is not a split: its media reaches the model whole, as before.
    (whole,) = worker._split_for_gradient_accumulation(_two_image_rows(), 1)
    assert whole["image_row_ids"].tolist() == [0, 1]


def test_gradient_accumulation_of_a_text_batch_is_unchanged():
    worker = _worker_with_model_type("llava")
    batch = {key: value for key, value in _two_image_rows().items() if key in ("input_ids", "attention_mask")}
    chunks = worker._split_for_gradient_accumulation(batch, 2)
    assert [chunk["input_ids"].tolist() for chunk in chunks] == [[[10, 11, 12, 13]], [[20, 21, 22, 23]]]
