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
