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

from .configuration_qwen4_moe import HAS_NATIVE_QWEN4_MOE
from .configuration_qwen4_moe import Qwen4MoeConfig
from .modeling_qwen4_exp import Qwen4ExpForConditionalGenerationPrimeRL
from .modeling_qwen4_exp import Qwen4ExpTextDecoderLayerPrimeRL
from .modeling_qwen4_exp import Qwen4ExpTextGatedResidualPrimeRL
from .modeling_qwen4_exp import Qwen4ExpTextNGramEmbeddingPrimeRL
from .modeling_qwen4_exp import Qwen4ExpTextPLELayerPrimeRL

if HAS_NATIVE_QWEN4_MOE:
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextPLELayer
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextSparseMoeBlock

    class Qwen4MoeTextDecoderLayerPrimeRL(Qwen4ExpTextDecoderLayerPrimeRL, Qwen4MoeTextDecoderLayer):
        pass

    class Qwen4MoeTextGatedResidualPrimeRL(Qwen4ExpTextGatedResidualPrimeRL, Qwen4MoeTextGatedResidual):
        pass

    class Qwen4MoeTextNGramEmbeddingPrimeRL(Qwen4ExpTextNGramEmbeddingPrimeRL, Qwen4MoeTextNGramEmbedding):
        pass

    class Qwen4MoeTextPLELayerPrimeRL(Qwen4ExpTextPLELayerPrimeRL, Qwen4MoeTextPLELayer):
        pass


class Qwen4MoeForConditionalGenerationPrimeRL(Qwen4ExpForConditionalGenerationPrimeRL):
    config_class = Qwen4MoeConfig
    if HAS_NATIVE_QWEN4_MOE:
        _residual_type = Qwen4MoeTextGatedResidual
        _residual_prime_type = Qwen4MoeTextGatedResidualPrimeRL
        _decoder_prime_type = Qwen4MoeTextDecoderLayerPrimeRL
        _moe_type = Qwen4MoeTextSparseMoeBlock
        _ple_prime_type = Qwen4MoeTextPLELayerPrimeRL
        _ngram_prime_type = Qwen4MoeTextNGramEmbeddingPrimeRL
