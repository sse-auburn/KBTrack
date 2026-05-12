"""
PyTorch forward hook for cross-species feature intertwining (Eq. 2).

    F̃ = α·F_A + (1 − α)·F_S,   α ~ U(0.3, 0.7)

The hook is attached to an intermediate backbone layer during the final
stage of transfer learning so that neither species dominates the learned
representation.
"""

import random

import torch


class FeatureIntertwineHook:
    """
    Replaces a layer's output with a stochastic convex combination of the
    layer's own output (primary domain) and a stored secondary feature map.

    Usage::

        hook = FeatureIntertwineHook()
        hook.register(model.model.model[6])
        # ... run model.train(...)
        hook.remove()
    """

    def __init__(self) -> None:
        self.secondary_feat: torch.Tensor | None = None
        self._handle = None

    def register(self, module: torch.nn.Module) -> None:
        self._handle = module.register_forward_hook(self._hook)

    def _hook(self, module, input, output: torch.Tensor) -> torch.Tensor:
        if self.secondary_feat is not None and output.shape == self.secondary_feat.shape:
            alpha = random.uniform(0.3, 0.7)
            return alpha * output + (1.0 - alpha) * self.secondary_feat
        return output

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
