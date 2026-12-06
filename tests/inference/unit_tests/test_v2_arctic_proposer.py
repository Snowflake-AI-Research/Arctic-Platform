"""Arctic proposal selection against v2 request slots and verification rows."""

from types import SimpleNamespace

import numpy as np
import torch

from arctic_platform.testing_utils import require_torch_gpu
from arctic_platform.inference.suffix_decoding import SuffixDecodingCache
from arctic_platform.inference.vllm.spec_dec.arctic_proposer import ArcticProposer, SuffixProposer


def _config(**overrides):
    values = dict(num_speculative_tokens=4, disable_by_batch_size=2,
                  suffix_cache_max_depth=16, suffix_cache_max_requests=100,
                  suffix_max_spec_factor=1.0, suffix_max_spec_offset=0.0,
                  suffix_min_token_prob=0.1)
    values.update(overrides)
    return SimpleNamespace(**values)


class _Draft:
    n_predict = 3

    def generate_proposals(self, input_ids, previous_hidden_states, num_predict_tokens):
        self.context_tokens = input_ids.clone()
        self.hidden_states = previous_hidden_states.clone()
        self.calls = getattr(self, 'calls', 0) + 1
        return input_ids[:, None].expand(-1, num_predict_tokens)


def _neural():
    proposer = ArcticProposer.__new__(ArcticProposer)
    proposer.device = torch.device('cpu')
    proposer.speculative_config = _config()
    proposer.num_speculative_steps = 4
    proposer.model = _Draft()
    proposer.suffix = None
    proposer.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=128))
    proposer.req_states = SimpleNamespace(total_len=SimpleNamespace(gpu=torch.tensor([23, 40, 10])))
    return proposer


def _propose(proposer, batch, hidden, sampled, rejected, last_sampled, **kwargs):
    return proposer.propose(batch, {}, {}, hidden, None, sampled, rejected,
                            last_sampled, None, None, None, **kwargs)


def test_neural_uses_last_accepted_hidden_row_and_request_slot_mapping():
    proposer = _neural()
    batch = SimpleNamespace(num_reqs=3, req_ids=['c', 'a', 'b'],
                            query_start_loc=torch.tensor([0, 3, 7, 10]),
                            idx_mapping=torch.tensor([2, 0, 1]))
    hidden = torch.arange(20).reshape(10, 2)
    drafts = _propose(proposer, batch, hidden, torch.tensor([2, 1, 3]),
                      torch.tensor([1, 3, 0]), torch.tensor([[101], [102], [103]]))
    assert torch.equal(proposer.model.hidden_states, hidden[[1, 3]])
    assert proposer.model.context_tokens.tolist() == [103, 101]
    assert drafts.tolist() == [[103, 103, 103, -1], [101, 101, 101, -1], [-1] * 4]
    assert proposer.last_draft_lengths == {'c': 3, 'a': 3, 'b': 0}


def test_neural_masks_partial_prefill_and_limits_model_length():
    proposer = _neural()
    proposer.req_states.total_len.gpu[0] = 126
    batch = SimpleNamespace(num_reqs=2, req_ids=['a', 'b'],
                            query_start_loc=torch.tensor([0, 2, 4]),
                            idx_mapping=torch.tensor([0, 1]))
    drafts = _propose(proposer, batch, torch.arange(8).reshape(4, 2),
                      torch.tensor([1, 0]), torch.tensor([1, 0]),
                      torch.tensor([[101], [102]]))
    assert drafts.tolist() == [[101, -1, -1, -1], [-1] * 4]


def test_neural_skip_drafting_does_not_execute_the_model():
    proposer = _neural()
    batch = SimpleNamespace(num_reqs=1, req_ids=['a'], idx_mapping=torch.tensor([0]))
    drafts = _propose(proposer, batch, None, torch.tensor([1]), None,
                      None, num_speculative_tokens=0)
    assert drafts.tolist() == [[-1] * 4]
    assert not hasattr(proposer.model, 'calls')


def test_hybrid_uses_suffix_score_even_when_width_equals_neural_heads():
    proposer = _neural()
    proposer.num_speculative_steps = 3
    proposer.speculative_config.num_speculative_tokens = 3

    class Suffix:
        def start_history_copy(self, *args):
            return None

        def propose(self, *args):
            self.last_draft_lengths = {'a': 2, 'b': 3}
            self.last_draft_scores = {'a': 3.1, 'b': 2.9}
            assert args[-2] is True
            return torch.tensor([[7, 8, -1], [9, 9, 9]])

    proposer.suffix = Suffix()
    batch = SimpleNamespace(num_reqs=2, req_ids=['a', 'b'],
                            query_start_loc=torch.tensor([0, 1, 2]), idx_mapping=torch.tensor([0, 1]))
    drafts = _propose(proposer, batch, torch.arange(4).reshape(2, 2),
                      torch.tensor([1, 1]), torch.tensor([0, 0]), torch.tensor([[101], [102], [103]]))
    assert drafts.tolist() == [[7, 8, -1], [102, 102, 102]]
    assert proposer.last_draft_lengths == {'a': 2, 'b': 3}


def test_suffix_preserves_cache_algorithm_and_does_not_duplicate_resumed_history():
    config = _config(num_speculative_tokens=3)
    prompt = [1, 2, 3, 1, 2, 3]
    response = [1, 2, 3]
    states = SimpleNamespace(
        req_id_to_index={'a': 0},
        total_len=SimpleNamespace(gpu=torch.tensor([len(prompt + response)])),
        prompt_len=SimpleNamespace(np=np.array([len(prompt)])),
        all_token_ids=SimpleNamespace(gpu=torch.tensor([prompt + response + [0] * 23])),
    )
    proposer = SuffixProposer(SimpleNamespace(speculative_config=config,
                                              model_config=SimpleNamespace(max_model_len=32)),
                              torch.device('cpu'), states)
    batch = SimpleNamespace(num_reqs=1, req_ids=['a'], idx_mapping=torch.tensor([0]))
    reference = SuffixDecodingCache(max_tree_depth=16, max_cached_requests=100)
    reference.start_request('a', prompt)
    reference.add_active_response('a', response)
    expected = reference.speculate('a', prompt + response, max_spec_tokens=3,
                                   max_spec_factor=1, max_spec_offset=0, min_token_prob=0.1).token_ids
    first = _propose(proposer, batch, None, torch.tensor([1]), None, None)
    assert first.tolist() == [expected + [-1] * (3 - len(expected))]
    resumed = _propose(proposer, batch, None, torch.tensor([1]), None, None)
    assert torch.equal(resumed, first)
    proposer.on_requests_finished({'a'})
    assert 'a' not in proposer.cache.active_requests
    assert 'a' in proposer.cache.cached_requests
    assert not proposer._lengths
    proposer.reset_state()
    assert not proposer.cache.cached_requests


def test_hybrid_scores_full_suffix_before_truncating(monkeypatch):
    config = _config(num_speculative_tokens=3)
    states = SimpleNamespace(
        req_id_to_index={'a': 0}, total_len=SimpleNamespace(gpu=torch.tensor([4])),
        prompt_len=SimpleNamespace(np=np.array([4])),
        all_token_ids=SimpleNamespace(gpu=torch.tensor([[1, 2, 3, 4] + [0] * 28])),
    )
    proposer = SuffixProposer(SimpleNamespace(speculative_config=config,
                                              model_config=SimpleNamespace(max_model_len=32)),
                              torch.device('cpu'), states)
    calls = []

    def speculate(*args, **kwargs):
        calls.append(kwargs['max_spec_tokens'])
        return SimpleNamespace(token_ids=[5, 6, 7, 8], score=3.5)

    monkeypatch.setattr(proposer.cache, 'speculate', speculate)
    batch = SimpleNamespace(num_reqs=1, req_ids=['a'], idx_mapping=torch.tensor([0]))
    drafts = _propose(proposer, batch, None, torch.tensor([1]), None, None, score_beyond_width=True)
    assert calls == [16]
    assert drafts.tolist() == [[5, 6, 7]]
    assert proposer.last_draft_scores == {'a': 3.5}


def test_suffix_recovers_when_token_history_jumps_or_rewinds():
    config = _config(num_speculative_tokens=2)
    states = SimpleNamespace(
        req_id_to_index={'a': 0}, total_len=SimpleNamespace(gpu=torch.tensor([3])),
        prompt_len=SimpleNamespace(np=np.array([3])),
        all_token_ids=SimpleNamespace(gpu=torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9] + [0] * 23])),
    )
    proposer = SuffixProposer(SimpleNamespace(speculative_config=config,
                                              model_config=SimpleNamespace(max_model_len=32)),
                              torch.device('cpu'), states)
    batch = SimpleNamespace(num_reqs=1, req_ids=['a'], idx_mapping=torch.tensor([0]))
    _propose(proposer, batch, None, torch.tensor([1]), None, None)
    states.total_len.gpu[0] = 9
    _propose(proposer, batch, None, torch.tensor([1]), None, None)
    assert proposer._history['a'] == list(range(1, 10))
    states.total_len.gpu[0] = 4
    _propose(proposer, batch, None, torch.tensor([1]), None, None)
    assert proposer._history['a'] == [1, 2, 3, 4]


@require_torch_gpu
def test_suffix_history_copy_waits_for_producer_stream(monkeypatch):
    device = torch.device('cuda')
    config = _config(num_speculative_tokens=2)
    states = SimpleNamespace(
        req_id_to_index={'a': 0}, total_len=SimpleNamespace(gpu=torch.zeros(1, dtype=torch.int32, device=device)),
        prompt_len=SimpleNamespace(np=np.array([4])),
        all_token_ids=SimpleNamespace(gpu=torch.zeros(1, 32, dtype=torch.int32, device=device)),
    )
    proposer = SuffixProposer(SimpleNamespace(speculative_config=config,
                                              model_config=SimpleNamespace(max_model_len=32)), device, states)
    batch = SimpleNamespace(num_reqs=1, req_ids=['a'], idx_mapping=torch.tensor([0], device=device))
    sampled = torch.tensor([1], device=device)
    tokens = torch.tensor([1, 2, 3, 4], device=device)
    torch.cuda.synchronize()
    producer = torch.cuda.Stream(device=device)
    waits = []
    original_wait = torch.cuda.Stream.wait_stream

    def record_wait(stream, other):
        waits.append((stream.cuda_stream, other.cuda_stream))
        return original_wait(stream, other)

    monkeypatch.setattr(torch.cuda.Stream, 'wait_stream', record_wait)
    with torch.cuda.stream(producer):
        torch.cuda._sleep(10_000_000)
        states.total_len.gpu[0] = 4
        states.all_token_ids.gpu[0, :4].copy_(tokens)
        host, event, _, packed = proposer.start_history_copy(batch, sampled)
    event.synchronize()
    assert waits == [(proposer.copy_stream.cuda_stream, producer.cuda_stream)]
    assert host[:6].tolist() == [4, 1, 1, 2, 3, 4]
    del packed
