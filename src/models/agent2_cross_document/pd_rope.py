import torch
import torch.nn as nn

class PDRoPE(nn.Module):

    def __init__(self, head_dim, base=10000.0):

        super().__init__()

        if head_dim % 2 != 0:
            raise ValueError(
                "RoPE head dimension must be even."
            )

        self.head_dim = head_dim
        self.base = base

    def forward(self, tensor, positions=None):

        # Expected shape: (batch, heads, sequence, head_dim)

        batch, heads, seq_len, dim = tensor.shape

        if dim != self.head_dim:
            raise ValueError("Unexpected head dimension.")

        device = tensor.device

        if positions is None:

            positions = torch.arange(
                seq_len,
                device=device
            ).float()

        else:

            positions = positions.to(
                device=device,
                dtype=torch.float32
            )

        frequencies = 1.0 / (
            self.base ** (
                torch.arange(
                    0,
                    dim,
                    2,
                    device=device
                ).float() / dim
            )
        )

        # Position-dependent frequency scaling.
        position_scale = 1.0 + (
            positions / max(seq_len, 1)
        )

        angles = (
            positions.unsqueeze(-1)
            * position_scale.unsqueeze(-1)
            * frequencies.unsqueeze(0)
        )

        cos = angles.cos()[None, None, :, :]
        sin = angles.sin()[None, None, :, :]

        even = tensor[..., 0::2]
        odd = tensor[..., 1::2]

        rotated_even = even * cos - odd * sin
        rotated_odd = even * sin + odd * cos

        rotated = torch.stack(
            [rotated_even, rotated_odd],
            dim=-1
        )

        return rotated.flatten(-2)