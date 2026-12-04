"""Optional spatial observation refinement; transition equations are unchanged."""
import math
import torch
from torch import nn


class PatchResidualEncoder(nn.Module):
    """Add a linear 2x2 patch summary to CLS, initialized exactly at zero.

    Keep the image encoder and latent width. This tests information lost by
    CLS pooling without adding a nonlinear prediction head or action features.
    The spatial summary belongs to the observation encoder, not dynamics.
    """
    def __init__(self, base, width=192, grid=2):
        super().__init__()
        if min(width, grid) < 1: raise ValueError('Positive spatial dimensions required')
        self.base, self.width, self.grid = base, width, grid
        with torch.random.fork_rng(devices=[]):
            self.patch_projection = nn.Linear(width*grid*grid, width, bias=False)
        nn.init.zeros_(self.patch_projection.weight)

    def forward(self, *args, **kwargs):
        output = self.base(*args, **kwargs)
        tokens = output.last_hidden_state
        side = math.isqrt(tokens.shape[1]-1)
        if side*side != tokens.shape[1]-1 or tokens.shape[-1] != self.width or side%self.grid:
            raise ValueError('Expected CLS followed by a square patch grid')
        patches = tokens[:, 1:].transpose(1, 2).reshape(-1, self.width, side, side)
        # Nonoverlapping integer grid reductions have deterministic backward
        # on CUDA/ROCm; adaptive pooling's backward is rejected by ROCm.
        block=side//self.grid
        summary=patches.reshape(-1,self.width,self.grid,block,self.grid,block).mean((3,5)).flatten(1)
        refined = tokens.clone()
        refined[:, 0] = tokens[:, 0] + self.patch_projection(summary)
        output.last_hidden_state = refined
        if isinstance(output, dict): output['last_hidden_state'] = refined
        return output
