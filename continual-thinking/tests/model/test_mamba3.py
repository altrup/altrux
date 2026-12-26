import torch
from mamba_ssm.modules.mlp import GatedMLP as OfficialGatedMLP
from torch.nn import RMSNorm as OfficialRMSNorm
from transformers import VaultGemmaConfig

from altrux.model.mamba3 import GatedMLP, RMSNorm


def test_rmsnorm():
    torch.manual_seed(42)

    d_model = 32
    eps = 1e-5

    actual = RMSNorm(d_model=d_model, eps=eps)
    expected = OfficialRMSNorm(d_model, eps=eps)
    actual.load_state_dict(expected.state_dict())

    for shape in [(2, 16, d_model), (2, d_model)]:
        x = torch.randn(shape)
        torch.testing.assert_close(actual(x), expected(x))


def test_gated_mlp():
    torch.manual_seed(42)

    d_model = 32
    d_hidden = 64
    bias = True

    actual = GatedMLP(d_model=d_model, d_hidden=d_hidden, bias=bias)
    expected = OfficialGatedMLP(
        d_model, hidden_features=d_hidden, bias=bias, multiple_of=1
    )
    actual.load_state_dict(expected.state_dict())

    for shape in [(2, 16, d_model), (2, d_model)]:
        x = torch.randn(shape)
        torch.testing.assert_close(actual(x), expected(x))
