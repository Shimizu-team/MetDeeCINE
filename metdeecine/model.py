"""Metabolism-informed graph neural network (MiGNN)."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

_ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU, "swish": nn.SiLU, "mish": nn.Mish}


class MiGNN(nn.Module):
    """Maps enzyme log fold changes X to metabolite log fold changes.

        M(0) = X (B * W_em)
        M(l) = M(l-1) + f(M(l-1) W_mm),   l = 1, ..., n_layers

    B is the enzyme-to-metabolite mask, ``*`` the element-wise product and f
    the activation. W_mm is dense and shared by all layers; the metabolite
    adjacency A enters only through the regularisation. There are no bias terms.
    """

    def __init__(self, enzyme_mask: np.ndarray, metabolite_adjacency: np.ndarray,
                 n_layers: int, activation: str):
        super().__init__()
        self.n_layers = n_layers
        self.activation_name = activation
        self.activation = _ACTIVATIONS[activation]()
        # The mask is stored column-major, as in the code used for the analyses reported in the paper.
        # With more than two threads, the last bits of the results depend on this memory layout.
        mask = torch.as_tensor(np.asfortranarray(enzyme_mask, dtype=np.float32))
        self.register_buffer("enzyme_mask", mask, persistent=False)
        self.register_buffer("adjacency", torch.as_tensor(metabolite_adjacency, dtype=torch.float32),
                             persistent=False)
        self.w_em = nn.Parameter(torch.empty(self.enzyme_mask.shape))
        self.w_mm = nn.Parameter(torch.empty(self.adjacency.shape))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Draw every weight from a normal distribution with mean 0 and SD 1 / sqrt(number of rows)."""
        for weight in (self.w_em, self.w_mm):
            nn.init.normal_(weight, mean=0.0, std=1.0 / math.sqrt(weight.shape[0]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        metabolite = torch.mm(x, self.enzyme_mask * self.w_em)
        for _ in range(self.n_layers):
            metabolite = metabolite + self.activation(torch.mm(metabolite, self.w_mm))
        return metabolite

    def penalty(self, lambda_enzyme_metabolite: float, lambda_reaction_sharing: float,
                lambda_other_pairs: float) -> torch.Tensor:
        """Weighted sum of the three regularisation terms.

        Squared L2 on the masked enzyme-to-metabolite weights and on the
        metabolite-to-metabolite weights of reaction-sharing pairs (A = 1);
        L1 on the metabolite-to-metabolite weights of all other pairs (A = 0).
        """
        masked = self.enzyme_mask * self.w_em
        shared = self.adjacency * self.w_mm
        other = (1 - self.adjacency) * self.w_mm
        return (lambda_enzyme_metabolite * (masked * masked).sum()
                + lambda_other_pairs * other.abs().sum()
                + lambda_reaction_sharing * (shared * shared).sum())


def masked_loss(prediction: torch.Tensor, target: torch.Tensor, kind: str) -> torch.Tensor:
    """Mean absolute ("mae") or squared ("mse") error over the measured entries of ``target``.

    Missing targets are NaN. They are excluded from the mean and ``target`` is not modified.
    A batch without any measured entry has no defined loss and raises an error.
    """
    measured = ~torch.isnan(target)
    if not measured.any():
        raise ValueError("a batch of sample pairs has no measured target value, so its loss is undefined")
    mask = measured.to(prediction.dtype)
    difference = prediction - torch.where(measured, target, torch.zeros_like(target))
    error = (mask * difference).abs() if kind == "mae" else mask * difference.pow(2)
    return error.sum() / mask.sum()
