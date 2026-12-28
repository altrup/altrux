from functools import partial

import torch
from mamba_ssm.modules.block import Block as OfficialBlock
from mamba_ssm.modules.mlp import GatedMLP as OfficialGatedMLP
from torch import nn
from transformers import VaultGemmaConfig

from altrux.model.mamba3 import Block, GatedMLP, RMSNorm


def test_rmsnorm():
    torch.manual_seed(42)

    d_model = 32
    eps = 1e-5

    actual = RMSNorm(d_model=d_model, eps=eps)
    expected = nn.RMSNorm(d_model, eps=eps)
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


def test_block():
    torch.manual_seed(42)

    d_model = 32
    bias = True
    eps = 1e-5

    class DummyMixer(nn.Linear):
        def forward(self, input, inference_params=None, **kwargs):
            return super().forward(input)

    actual = Block(
        mixer=DummyMixer(d_model, d_model, bias=bias),
        mlp=nn.Linear(d_model, d_model, bias=bias),
        d_model=d_model,
        eps=eps,
        residual_in_fp32=True,
    )
    expected = OfficialBlock(
        dim=d_model,
        mixer_cls=partial(DummyMixer, d_model, bias=bias),
        mlp_cls=partial(nn.Linear, d_model, bias=bias),
        norm_cls=partial(nn.RMSNorm, eps=eps),
        fused_add_norm=False,
        residual_in_fp32=True,
    )
    actual.load_state_dict(expected.state_dict())

    for shape in [(2, 16, d_model), (2, d_model)]:
        hidden_state = torch.randn(shape)
        residual = torch.randn(shape)
        torch.testing.assert_close(
            actual(hidden_state, residual), expected(hidden_state, residual)
        )
        torch.testing.assert_close(actual(hidden_state), expected(hidden_state))
