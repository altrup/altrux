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


def _apply_rope(
    x: torch.Tensor,  # (..., N)
    angles: torch.Tensor,  # (..., N // 2)
):
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    even = x[..., 0::2]
    odd = x[..., 1::2]

    even_rope = even * cos - odd * sin
    odd_rope = even * sin + odd * cos
    return torch.stack([even_rope, odd_rope], dim=-1).reshape(x.shape)


def mamba3_mimo_ref(
    *,
    x: torch.Tensor,  # (B, L, H, R, P)
    B_in: torch.Tensor,  # (B, L, H, R, N)
    C_in: torch.Tensor,  # (B, L, H, R, N)
    dt: torch.Tensor,  # (B, L, H)
    A: torch.Tensor,  # (B, L, H)
    trap: torch.Tensor,  # (B, L, H)
    angles: torch.Tensor,  # (B, L, H, N // 2)
    D: torch.Tensor,  # (H,)
    initial_state: torch.Tensor | None = None,  # (B, H, P, N)
    return_final_state: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    initial_dtype = x.dtype
    x = x.float()
    B_in = B_in.float()
    C_in = C_in.float()
    dt = dt.float()
    A = A.float()
    trap = trap.float()
    angles = angles.float()
    D = D.float()
    initial_state = initial_state.float() if initial_state is not None else None

    angles_cum = torch.cumsum(angles * dt.unsqueeze(-1), 1)
    B_rope = _apply_rope(B_in, angles_cum.unsqueeze(-2))
    C_rope = _apply_rope(C_in, angles_cum.unsqueeze(-2))

    alpha = torch.exp(A * dt)
    lambd = torch.sigmoid(trap)
    beta = (1.0 - lambd) * dt * alpha
    gamma = lambd * dt

    alpha = alpha[..., None, None]
    beta = beta[..., None, None]
    gamma = gamma[..., None, None]

    B, L, H, _, P = x.shape
    N = B_in.shape[-1]
    h = (
        initial_state
        if initial_state is not None
        else torch.zeros([B, H, P, N], device=x.device, dtype=torch.float32)
    )
    y_t = []

    U_prev = torch.zeros([B, H, P, N], device=x.device, dtype=torch.float32)
    for t in range(L):
        U_t = torch.einsum("bhrp,bhrn->bhpn", x[:, t, ...], B_rope[:, t, ...])
        h = alpha[:, t, ...] * h + beta[:, t, ...] * U_prev + gamma[:, t, ...] * U_t
        y_t.append(
            torch.einsum("bhpn,bhrn->bhrp", h, C_rope[:, t, ...])
            + D[None, :, None, None] * x[:, t, ...]
        )
        U_prev = U_t
    y = torch.stack(y_t, dim=1).to(dtype=initial_dtype)

    if return_final_state:
        return (y, h)
    return y
