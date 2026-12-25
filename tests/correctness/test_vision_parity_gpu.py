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

"""Stage 1 of the vision parity probe with vLLM's own tower: the GPU check of ``diagnostics/vision_parity_vllm.py``.

Needs CUDA and vLLM 0.35.0, so it skips on CPU hosts (and in CI's CPU jobs); run it on a GPU host first, before
trusting any stage-1 sampler number.
"""

import json
import os
import tempfile
import unittest

import torch

from arctic_platform.testing_utils import require_torch_gpu
from arctic_platform.testing_utils import require_vllm_module

QWEN3_VL = "vllm.model_executor.models.qwen3_vl"


@require_torch_gpu
class TestVisionParityStage1Gpu(unittest.TestCase):
    def setUp(self):
        from PIL import Image

        self.tmp = tempfile.TemporaryDirectory()
        self.images = f"{self.tmp.name}/images"
        os.makedirs(self.images)
        generator = torch.Generator().manual_seed(0)
        for index, (width, height) in enumerate([(64, 64), (96, 64), (64, 128)]):
            pixels = torch.randint(0, 256, (height, width, 3), generator=generator, dtype=torch.uint8).numpy()
            Image.fromarray(pixels).save(f"{self.images}/{index:02d}.png")

    def tearDown(self):
        self.tmp.cleanup()

    @require_vllm_module(QWEN3_VL)
    def test_both_sides_hook_every_named_stage(self):
        from arctic_platform.correctness.diagnostics import vision_parity as vp
        from arctic_platform.correctness.diagnostics import vision_parity_vllm

        config = vp.model_config("tiny")
        images = vp.load_images(self.images)
        pixels, grids, _how = vp.trainer_media("tiny", config, images, ["a"])
        vision = config.vision_config
        names = vp.stage_names(vision.depth, vision.deepstack_visual_indexes)
        trainer = vp.build_trainer_tower(config, torch.bfloat16, "cuda")
        same_pixels = pixels.to(torch.bfloat16).to("cuda")
        out_trainer = vp.capture_trainer(trainer, same_pixels, grids, names)
        out_sampler, backend, reasons = vision_parity_vllm.capture_sampler(
            trainer, config, same_pixels, grids, names, model="tiny"
        )
        self.assertEqual(set(out_trainer), set(names))
        self.assertEqual(set(out_sampler), set(names), msg=f"vLLM stages captured: {sorted(out_sampler)}, {reasons}")
        self.assertEqual(reasons, {})
        for stage in names:
            self.assertEqual(out_trainer[stage].shape, out_sampler[stage].shape, msg=stage)
            self.assertTrue(torch.isfinite(out_sampler[stage].float()).all(), msg=stage)
        self.assertIsNotNone(backend)

    @require_vllm_module(QWEN3_VL)
    def test_stage1_cli_fills_the_sampler_rows(self):
        from arctic_platform.correctness.diagnostics import vision_parity as vp

        out = f"{self.tmp.name}/out.json"
        args = ["--stage", "1", "--model", "tiny", "--images", self.images, "--device", "cuda", "--packed"]
        code = vp.main(args + ["--json", out])
        with open(out) as handle:
            result = json.load(handle)
        self.assertEqual(code, 0, msg=result)
        self.assertTrue(result["sampler"]["available"], msg=result["sampler"])
        self.assertEqual(result["config"]["dtype_sampler"], "bfloat16")
        for stage, row in result["stages"].items():
            self.assertIsNotNone(row["trainer_vs_sampler"], msg=stage)
            self.assertEqual(row["trainer_vs_sampler"]["nonfinite"], 0, msg=stage)
            # Same weights, same pixels, same dtype: the two towers are close (not bitwise; kernels differ).
            self.assertGreater(row["trainer_vs_sampler"]["cos_min"], 0.99, msg=(stage, row))
        self.assertTrue(result["aa_floor"], msg="--packed on CUDA measures the sampler's A/A floor")

    @require_vllm_module(QWEN3_VL)
    def test_zz_rung_d_runs_the_sampler_batch_invariant(self):
        """Rung d on CUDA: vLLM's batch-invariant mode on for the sampler tower; every row is filled. Named to sort last in the
        class: the mode overrides aten for the rest of the process."""
        from arctic_platform.correctness.diagnostics import vision_parity as vp

        out = f"{self.tmp.name}/out.json"
        args = ["--stage", "1", "--model", "tiny", "--images", self.images, "--device", "cuda", "--packed"]
        code = vp.main(args + ["--rungs", "a,d", "--json", out])
        with open(out) as handle:
            result = json.load(handle)
        self.assertEqual(code, 0, msg=result)
        self.assertTrue(result["config"]["sampler_batch_invariant"], msg=result["config"])
        for stage, row in result["stages"].items():
            self.assertIsNotNone(row["trainer_vs_sampler"], msg=(stage, row))
