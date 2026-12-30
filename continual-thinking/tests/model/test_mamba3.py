from functools import partial

import pytest
import torch
from mamba_ssm.modules.block import Block as OfficialBlock
from mamba_ssm.modules.mlp import GatedMLP as OfficialGatedMLP
from mamba_ssm.ops.tilelang.mamba3.mamba3_mimo import mamba3_mimo
from torch import nn

from altrux.model.mamba3 import Block, GatedMLP, RMSNorm, mamba3_mimo_ref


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


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Official mamba3_mimo requires CUDA",
)
def test_mamba3_mimo_ref():
    torch.manual_seed(42)
    device = "cuda"
    dtype = torch.bfloat16

    B = 2
    L = 64
    H = 4
    R = 4
    P = 64
    N = 16  # Must be even for RoPE

    V = torch.randn((B, L, H, P), device=device, dtype=dtype)
    B_in = torch.randn((B, L, H, R, N), device=device, dtype=dtype)
    C_in = torch.randn((B, L, H, R, N), device=device, dtype=dtype)
    dt = torch.rand((B, L, H), device=device, dtype=torch.float32) * 0.1 + 0.01
    A = -torch.rand((B, L, H), device=device, dtype=torch.float32) - 0.1
    trap = torch.randn((B, L, H), device=device, dtype=torch.float32)
    angles = torch.randn((B, L, H, N // 2), device=device, dtype=torch.float32)
    D = torch.randn((H,), device=device, dtype=torch.float32)

    Q_bias = torch.zeros((H, R, N), device=device, dtype=torch.float32)
    K_bias = torch.zeros((H, R, N), device=device, dtype=torch.float32)
    MIMO_V = torch.ones((H, R, P), device=device, dtype=torch.float32)
    MIMO_Z = torch.ones((H, R, P), device=device, dtype=torch.float32)
    MIMO_Out = torch.ones((H, R, P), device=device, dtype=torch.float32)
    Z = torch.ones((B, L, H, P), device=device, dtype=dtype)

    x_ref = V.unsqueeze(-2) * MIMO_V[None, None, ...].to(dtype)
    y_ref = mamba3_mimo_ref(
        x=x_ref, B_in=B_in, C_in=C_in, dt=dt, A=A, trap=trap, angles=angles, D=D
    )
    assert isinstance(y_ref, torch.Tensor)
    y_ref = (
        (
            y_ref.float()
            * torch.nn.functional.silu(Z.float().unsqueeze(-2) * MIMO_Z)
            * MIMO_Out
        )
        .sum(dim=-2)
        .to(dtype)
    )

    y_official = mamba3_mimo(
        Q=C_in,
        K=B_in,
        V=V,
        ADT=A * dt,
        DT=dt,
        Trap=trap,
        Q_bias=Q_bias,
        K_bias=K_bias,
        MIMO_V=MIMO_V,
        MIMO_Z=MIMO_Z,
        MIMO_Out=MIMO_Out,
        Angles=angles,
        D=D,
        Z=Z,
        chunk_size=64,
        rotary_dim_divisor=2,
        dtype=dtype,
    )

    torch.testing.assert_close(y_ref, y_official)
