import torch
import torch.nn.functional as F
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, *, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))  # [d_model,]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [..., d_model]
        """
        x_float = x.float()
        return (
            x_float
            * torch.rsqrt(
                torch.mean(torch.square(input=x_float), dim=-1, keepdim=True) + self.eps
            )
            * self.weight
        ).to(x.dtype)


class GatedMLP(nn.Module):
    def __init__(self, *, d_model: int, d_hidden: int, bias: bool = False):
        super().__init__()

        # Using 2*d_hidden for SiLU gate + values
        self.fc1 = nn.Linear(d_model, 2 * d_hidden, bias=bias)
        self.fc2 = nn.Linear(d_hidden, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [..., d_model]
        """
        y, gate = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(y * F.silu(gate))


class Block(nn.Module):
    def __init__(
        self,
        *,
        mixer: nn.Module,
        mlp: nn.Module | None = None,
        d_model: int,
        eps: float = 1e-5,
        residual_in_fp32: bool = False,
    ):
        super().__init__()

        self.residual_in_fp32 = residual_in_fp32

        self.mixer = mixer
        self.norm = RMSNorm(d_model=d_model, eps=eps)
        self.mlp = mlp
        self.norm2 = RMSNorm(d_model=d_model, eps=eps) if self.mlp is not None else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        hidden_states: [..., d_model]
        residual: [..., d_model]
        """
        residual = (hidden_states + residual) if residual is not None else hidden_states
        if self.residual_in_fp32:
            residual = residual.float()
        hidden_states = self.mixer(self.norm(residual.to(dtype=self.norm.weight.dtype)))

        if self.mlp is not None:
            assert self.norm2 is not None, "Norm2 not defined while MLP is"
            residual = (
                (hidden_states + residual) if residual is not None else hidden_states
            )
            hidden_states = self.mlp(
                self.norm2(residual.to(dtype=self.norm2.weight.dtype))
            )

        return (hidden_states, residual)
