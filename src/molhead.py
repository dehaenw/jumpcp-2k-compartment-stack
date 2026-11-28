"""Molecule-conditioned classifier head over normalised image features.

Instead of a free 2,000-way linear layer, the class weight matrix is built from
each compound's molecular features:

    W = g(mol) * alpha + R          R = free per-class residual embedding
    logits = scale * normalise(z) @ normalise(W).T + bias

With a fixed 2,000-class label set this is the useful form of image/molecule
contrastive alignment: `g` shares statistical strength across compounds with a
common protein target or scaffold, while `R` lets classes whose structure says
nothing about their phenotype (the 8 positive controls) fit unconstrained.
Setting alpha=0 recovers an ordinary linear classifier; freezing R at zero gives
a pure zero-shot-style structural head.
"""
from __future__ import annotations
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.environ.get("JUMPCP_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_molecular_features(use_ecfp=True, use_desc=True, use_moa=True,
                            ecfp_max_bits=2048) -> tuple[np.ndarray, list[str]]:
    """Per-label molecular feature matrix (2000, d), standardised."""
    m = np.load(f"{ROOT}/data/molecular.npz", allow_pickle=True)
    blocks, tags = [], []
    if use_ecfp:
        e = np.log1p(m["ecfp_counts"].astype(np.float32))
        keep = e.std(0) > 0
        if keep.sum() > ecfp_max_bits:
            order = np.argsort(-e.std(0))[:ecfp_max_bits]
            keep = np.zeros_like(keep); keep[order] = True
        blocks.append(e[:, keep]); tags.append(f"ecfp[{int(keep.sum())}]")
    if use_desc:
        d = m["descriptors"].astype(np.float32)
        d = np.sign(d) * np.log1p(np.abs(d))
        blocks.append(d); tags.append(f"desc[{d.shape[1]}]")
    if use_moa:
        mo = np.load(f"{ROOT}/data/moa.npz", allow_pickle=True)
        T = mo["target_matrix"].astype(np.float32)
        keep = T.sum(0) >= 2          # a target seen on only one compound adds nothing
        T = T[:, keep]
        ann = mo["annotated"].astype(np.float32)[:, None]
        blocks.append(np.hstack([T, ann])); tags.append(f"moa[{T.shape[1]}+1]")
    X = np.hstack(blocks).astype(np.float32)
    mu, sd = X.mean(0), X.std(0)
    X = (X - mu) / np.where(sd > 1e-6, sd, 1.0)
    return X.astype(np.float32), tags


class MLP(nn.Module):
    def __init__(self, d_in: int, dims: tuple[int, ...], d_out: int, p: float = 0.2):
        super().__init__()
        layers: list[nn.Module] = []
        d = d_in
        for h in dims:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(p)]
            d = h
        layers += [nn.Linear(d, d_out)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class MolConditionedClassifier(nn.Module):
    def __init__(self, d_img: int, mol: np.ndarray, d_emb: int = 256,
                 img_dims=(1024, 512), mol_dims=(512,), n_classes: int = 2000,
                 alpha: float = 1.0, use_residual: bool = True, p_drop: float = 0.2):
        super().__init__()
        self.register_buffer("mol", torch.from_numpy(mol))
        self.img = MLP(d_img, img_dims, d_emb, p_drop)
        self.molenc = MLP(mol.shape[1], mol_dims, d_emb, p_drop)
        self.alpha = alpha
        self.use_residual = use_residual
        self.residual = nn.Parameter(torch.zeros(n_classes, d_emb))
        if use_residual:
            nn.init.normal_(self.residual, std=0.01)
        self.bias = nn.Parameter(torch.zeros(n_classes))
        self.logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))

    def class_weights(self) -> torch.Tensor:
        W = self.alpha * self.molenc(self.mol)
        if self.use_residual:
            W = W + self.residual
        return W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.normalize(self.img(x), dim=-1)
        W = F.normalize(self.class_weights(), dim=-1)
        return self.logit_scale.clamp(max=np.log(100)).exp() * (z @ W.t()) + self.bias

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.img(x), dim=-1)
