from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm.v1.worker.gpu.sample.logits_processor.interface")

from arctic_platform.inference.vllm import forced_tokens  # noqa: E402


def _processor(max_num_reqs=4, max_len=16, prompt_lens=(3, 5, 2, 0)):
    config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=max_len))
    states = SimpleNamespace(device=torch.device("cpu"), max_num_reqs=max_num_reqs,
                             prompt_len=SimpleNamespace(gpu=torch.tensor(prompt_lens, dtype=torch.int32)))  # fmt: skip
    return forced_tokens.ForcedTokens(config, states)


def _params(tokens=None, max_tokens=None):
    return SimpleNamespace(extra_args=None if tokens is None else {forced_tokens.FORCED_TOKENS_KEY: tokens},
                           max_tokens=max_tokens)  # fmt: skip


def test_each_row_keeps_only_its_requests_next_given_token():
    processor = _processor()
    assert processor.add_request(0, _params([7, 1, 4]))
    assert not processor.add_request(1, _params())
    assert processor.add_request(2, _params([5, 6]))
    logits = torch.arange(3 * 9, dtype=torch.float32).reshape(3, 9)
    untouched = logits[1].clone()
    # Slot 0 (prompt 3) samples its second output token at position 3; slot 2 (prompt 2) its first at position 1.
    ctx = SimpleNamespace(expanded_idx_mapping=torch.tensor([0, 1, 2]), pos=torch.tensor([3, 9, 1]))
    out = processor.apply(logits, ctx)

    assert torch.isinf(out[0]).sum() == 8 and out[0, 1] == 1
    assert torch.equal(out[1], untouched)
    assert torch.isinf(out[2]).sum() == 8 and out[2, 5] == 2 * 9 + 5


def test_a_recycled_slot_forgets_its_previous_request():
    processor = _processor()
    processor.add_request(0, _params([7, 1, 4]))
    processor.add_request(0, _params())
    logits = torch.zeros(1, 9)
    processor.apply(logits, SimpleNamespace(expanded_idx_mapping=torch.tensor([0]), pos=torch.tensor([2])))

    assert not torch.isinf(logits).any()


@pytest.mark.parametrize("tokens, max_tokens", [([], None), ([3, -1], None), ([3, 4], 3)])
def test_invalid_given_tokens_are_refused(tokens, max_tokens):
    with pytest.raises(ValueError, match=forced_tokens.FORCED_TOKENS_KEY):
        forced_tokens.ForcedTokens.validate_params(_params(tokens, max_tokens))


def test_rescoring_params_generate_exactly_the_given_tokens():
    params = forced_tokens.rescoring_sampling_params([9, 8, 7], seed=1)

    assert params["max_tokens"] == 3 and "min_tokens" not in params
    assert params["ignore_eos"] and params["logprobs"] == 0 and params["temperature"] == 1.0
    assert params["extra_args"] == {forced_tokens.FORCED_TOKENS_KEY: [9, 8, 7]} and params["seed"] == 1
    assert forced_tokens.PROCESSOR == "arctic_platform.inference.vllm.forced_tokens:ForcedTokens"
