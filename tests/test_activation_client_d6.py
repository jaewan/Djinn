"""Step 4b D6 client helpers: returned capture values and inline patch tensors."""
import pytest
import torch

from djinn.frontend.core import activation_patch as client


def _model():
    return torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))


def test_wire_names_match_the_server():
    from djinn.server.activation_hooks import VALUE_INPUT_PREFIX
    from djinn.server.server import DjinnServer
    assert client.VALUE_INPUT_PREFIX == VALUE_INPUT_PREFIX
    merged = DjinnServer._attach_returned_activations(torch.ones(1), {"x": torch.zeros(1)})
    assert set(merged) == {client.RESULT_OUTPUT_KEY, client.RETURNED_KEY_PREFIX + "x"}


def test_capture_return_value_round_trip():
    model = _model()
    with client.capture_activation(model, "0", return_value=True) as wanted, \
            client.capture_activation(model, "1") as plain:
        directives = client.pending_directives()
        assert [d.get("return") for d in directives["capture"]] == [True, None]
        output, value = torch.ones(2), torch.arange(4.)
        response = {"output": output, "activation:" + wanted.state_id: value}
        assert client.settle_returned_values(response, {}) is output
        assert torch.equal(wanted.value, value)
        with pytest.raises(client.ActivationPatchError, match="did not request"):
            plain.value
        # An unrequested response shape passes through untouched.
        assert client.settle_returned_values(output, {}) is output


def test_omitted_value_raises_instead_of_returning_none():
    with client.capture_activation(_model(), "0", return_value=True) as wanted:
        output = torch.ones(2)
        assert client.settle_returned_values(output, {"activation_values_omitted": "cap"}) is output
        with pytest.raises(client.ActivationPatchError, match="no value was returned"):
            wanted.value


def test_inline_tensor_patch_travels_as_a_request_value_and_is_cleared():
    source = torch.randn(1, 3, 4)
    with pytest.raises(client.ActivationPatchError, match="inline=True"):
        with client.patch_activation(_model(), "0", source):
            pass                                  # a bare tensor is still refused
    with client.patch_activation(_model(), "0", source, positions=[1], inline=True):
        directives = client.pending_directives()
        (patch,) = directives["patch"]
        assert "state_id" not in patch and patch["positions"] == [1]
        values = client.pending_values()
        assert list(values) == [client.VALUE_INPUT_PREFIX + patch["value"]]
        assert torch.equal(values[client.VALUE_INPUT_PREFIX + patch["value"]], source)
    assert client.pending_directives() is None and client.pending_values() == {}


def test_returned_values_are_split_from_a_dict_output_too():
    with client.capture_activation(_model(), "0", return_value=True) as wanted:
        value = torch.arange(4.)
        response = {"logits": torch.ones(2), "hidden": torch.zeros(1), "activation:" + wanted.state_id: value}
        rest = client.settle_returned_values(response, {})
        assert set(rest) == {"logits", "hidden"} and torch.equal(wanted.value, value)
