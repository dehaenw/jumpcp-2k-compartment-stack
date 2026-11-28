"""5-channel ResNet18 image encoder + the molecule-conditioned head."""
from __future__ import annotations
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import torchvision


def create_resnet18(in_ch: int = 5, d_emb: int = 256, pretrained: bool = False) -> nn.Module:
    w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.resnet18(weights=w)
    old = m.conv1
    m.conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
    if pretrained:
        with torch.no_grad():
            m.conv1.weight.copy_(old.weight.mean(1, keepdim=True).repeat(1, in_ch, 1, 1)
                                 * (3.0 / in_ch))
    m.fc = nn.Linear(512, d_emb)
    return m


class CNNMolClassifier(nn.Module):
    """ResNet18 trunk, class weights built from molecular features + free residual."""

    def __init__(self, mol: np.ndarray, d_emb: int = 256, n_classes: int = 2000,
                 alpha: float = 1.0, use_residual: bool = True,
                 pretrained: bool = False, mol_dims=(512,), p_drop: float = 0.2) -> None:
        super().__init__()
        from molhead import MLP
        self.trunk = create_resnet18(5, d_emb, pretrained)
        self.register_buffer("mol", torch.from_numpy(mol))
        self.molenc = MLP(mol.shape[1], mol_dims, d_emb, p_drop)
        self.alpha = alpha
        self.use_residual = use_residual
        self.residual = nn.Parameter(torch.zeros(n_classes, d_emb))
        if use_residual:
            nn.init.normal_(self.residual, std=0.01)
        self.bias = nn.Parameter(torch.zeros(n_classes))
        self.logit_scale = nn.Parameter(torch.tensor(float(np.log(1 / 0.07))))

    def class_weights(self) -> torch.Tensor:
        W = self.alpha * self.molenc(self.mol)
        return W + self.residual if self.use_residual else W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.normalize(self.trunk(x), dim=-1)
        W = F.normalize(self.class_weights(), dim=-1)
        return self.logit_scale.clamp(max=float(np.log(100))).exp() * (z @ W.t()) + self.bias
