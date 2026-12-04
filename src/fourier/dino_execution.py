"""Equivalent frame-causal DINO attention with an explicit execution profile.

Each frame attends all patches through its own frame. Splitting queries by
frame removes the dense mask and lets PyTorch choose a fused attention kernel.
Dropout probabilities and learned parameters are unchanged. Kernel selection
can change rounding and dropout draws, so this is recorded separately from the
original execution and must pass device-specific acceptance before deployment.
"""
from contextlib import contextmanager
import types
import torch
from torch.nn import functional as F

PROFILE = 'dinowm_frame_block_attention_v1'


def frame_block_attention(self, x):
    batch, length, _ = x.shape
    patches = self._fourier_frame_patches
    if not 0 < length <= self.bias.shape[-1]:
        raise ValueError('DINO attention input exceeds its recorded context')
    x = self.norm(x)
    q, k, v = [part.reshape(batch, length, self.heads, -1).transpose(1, 2)
               for part in self.to_qkv(x).chunk(3, dim=-1)]
    probability = self.dropout.p if self.training else 0.0
    blocks = []
    for start in range(0, length, patches):
        end = min(start + patches, length)
        blocks.append(F.scaled_dot_product_attention(
            q[:, :, start:end], k[:, :, :end], v[:, :, :end],
            dropout_p=probability, is_causal=False))
    output = torch.cat(blocks, dim=2).transpose(1, 2).reshape(batch, length, -1)
    return self.to_out(output)


def install(model):
    from stable_worldmodel.wm.prejepa.module import Attention
    predictor = getattr(model, 'predictor', None)
    if predictor is None or not hasattr(predictor, 'num_patches'):
        return False
    patches = int(predictor.num_patches)
    modules = [m for m in predictor.modules() if isinstance(m, Attention)]
    for attention in modules:
        size = attention.bias.shape[-1]
        frames = torch.arange(size, device=attention.bias.device) // patches
        expected = frames[:, None] >= frames[None, :]
        if not torch.equal(attention.bias[0, 0] == 1, expected):
            raise ValueError('Attention mask is not the released frame-causal mask')
        attention._fourier_frame_patches = patches
        attention.forward = types.MethodType(frame_block_attention, attention)
    return bool(modules)


@contextmanager
def enabled():
    """Apply only to newly instantiated PreJEPA models in this scope."""
    import hydra
    from stable_worldmodel.wm.prejepa.prejepa import PreJEPA
    original = hydra.utils.instantiate
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    def instantiate(*args, **kwargs):
        result = original(*args, **kwargs)
        if isinstance(result, PreJEPA):
            assert install(result), 'No released predictor attention found'
        return result
    hydra.utils.instantiate = instantiate
    try:
        yield
    finally:
        hydra.utils.instantiate = original
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


@contextmanager
def spawn_loaders():
    """Avoid forking initialized CUDA/HDF5 threads during cursor recovery."""
    from functools import wraps
    import fourier.baselines as baselines
    original_stateful = baselines.StatefulDataLoader
    original_init = torch.utils.data.DataLoader.__init__
    def stateful(*args, **kwargs):
        if kwargs.get('num_workers',0)>0:
            kwargs.setdefault('multiprocessing_context','spawn')
        return original_stateful(*args,**kwargs)
    @wraps(original_init)
    def initialize(self,*args,**kwargs):
        if kwargs.get('num_workers',0)>0:
            kwargs.setdefault('multiprocessing_context','spawn')
        return original_init(self,*args,**kwargs)
    baselines.StatefulDataLoader = stateful
    torch.utils.data.DataLoader.__init__ = initialize
    try:
        yield
    finally:
        baselines.StatefulDataLoader = original_stateful
        torch.utils.data.DataLoader.__init__ = original_init
