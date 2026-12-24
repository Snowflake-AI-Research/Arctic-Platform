import pytest
import torch

from arctic_platform.model.implementations.vllm_aligned import rescored


def test_values_come_from_the_sampler_and_the_gradient_from_the_stock_logprobs():
    weight = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    stock = torch.log_softmax(weight, dim=0)[None]
    values = torch.tensor([[-9.0, -0.5, -7.0]])
    trained = torch.tensor([[False, True, True]])
    out = rescored.straight_through(stock, values, trained)

    assert out[0, 0] == stock[0, 0] and out[0, 1] == -0.5 and out[0, 2] == -7.0
    out[0, 1:].sum().backward()
    reference = weight.detach().clone().requires_grad_(True)
    torch.log_softmax(reference, dim=0)[1:].sum().backward()
    assert torch.equal(weight.grad, reference.grad)


def test_a_non_finite_value_at_a_trained_position_is_refused():
    stock = torch.zeros(1, 2)
    with pytest.raises(ValueError, match="non-finite"):
        rescored.straight_through(stock, torch.tensor([[float("nan"), 0.0]]), torch.tensor([[True, True]]))
    rescored.straight_through(stock, torch.tensor([[float("nan"), 0.0]]), torch.tensor([[False, True]]))


class _Model(torch.nn.Module):
    def forward(self, input_ids=None, labels=None, **kwargs):
        if labels is None:
            return {"logits": torch.zeros(1)}
        return {"logprobs": torch.full(labels.shape, -1.0), "entropy": None}


def test_the_forward_takes_the_values_for_the_trained_labels():
    model = _Model()
    rescored.apply_vllm_aligned_rescored(model)
    rescored.apply_vllm_aligned_rescored(model)
    labels = torch.tensor([[-100, 5, 6]])
    out = model(input_ids=labels, labels=labels, **{rescored.VALUES_KWARG: torch.tensor([[0.0, -2.0, -3.0]])})

    assert out["logprobs"].tolist() == [[-1.0, -2.0, -3.0]] and "entropy" in out
    assert "logits" in model(input_ids=labels)
    with pytest.raises(ValueError, match=rescored.VALUES_KWARG):
        model(input_ids=labels, labels=labels)


def test_the_deepseek_v41_loader_takes_the_option():
    from arctic_platform.model.loaders.deepseek_v41 import DeepseekV41Options

    assert DeepseekV41Options.model_validate({"vllm_aligned": True}).vllm_aligned
    assert not DeepseekV41Options.model_validate({}).vllm_aligned
