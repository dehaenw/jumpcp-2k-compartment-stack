"""Plate-level control normalisation + per-source sphering (TVN).

The evaluation server hands adapt()/predict() the negative controls for the
test plates, so exactly this normalisation is reproducible at inference time
on unseen sources. This is the step the released baselines omit.
"""
from __future__ import annotations
import numpy as np

MAD_SCALE = 1.4826
MIN_CONTROLS = 8


def _robust_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.median(x, axis=0)
    mad = np.median(np.abs(x - med), axis=0) * MAD_SCALE
    return med, mad


class ControlNormalizer:
    """Robust z-score against same-plate DMSO controls, with a fallback chain.

    Levels tried in order: plate -> batch -> source -> global. A level is used
    only if it has at least MIN_CONTROLS control wells.
    """

    def __init__(self, min_controls: int = MIN_CONTROLS) -> None:
        self.min_controls = min_controls
        self.stats: dict[tuple[str, tuple], tuple[np.ndarray, np.ndarray]] = {}
        self.global_: tuple[np.ndarray, np.ndarray] | None = None

    def fit(self, X: np.ndarray, source: np.ndarray, batch: np.ndarray,
            plate: np.ndarray) -> "ControlNormalizer":
        """X: control-well features. source/batch/plate: aligned id arrays."""
        self.global_ = _robust_stats(X)
        for level, keys in (("plate", (source, batch, plate)),
                            ("batch", (source, batch)),
                            ("source", (source,))):
            comb = np.array(list(zip(*keys)), dtype=object)
            flat = np.array(["\x00".join(map(str, r)) for r in comb])
            for key in np.unique(flat):
                sel = flat == key
                if sel.sum() >= self.min_controls:
                    self.stats[(level, key)] = _robust_stats(X[sel])
        return self

    def _lookup(self, source: str, batch: str, plate: str):
        for level, key in (("plate", f"{source}\x00{batch}\x00{plate}"),
                           ("batch", f"{source}\x00{batch}"),
                           ("source", f"{source}")):
            st = self.stats.get((level, key))
            if st is not None:
                return st, level
        return self.global_, "global"

    def transform(self, X: np.ndarray, source: np.ndarray, batch: np.ndarray,
                  plate: np.ndarray, return_levels: bool = False,
                  scale: bool = True):
        """Centre on the plate median; divide by the plate MAD only if `scale`.

        Measured on transfer to an unseen source, the MAD division is harmful:
        it is estimated from ~32 wells per plate and injects more noise than the
        scale difference it removes (POSCON 8-way 0.59 -> 0.26, TARGET 293-way
        0.049 -> 0.002). Centring alone is the part that helps.
        """
        out = np.empty_like(X, dtype=np.float32)
        levels = np.empty(len(X), dtype=object)
        keys = np.array([f"{s}\x00{b}\x00{p}" for s, b, p in zip(source, batch, plate)])
        for key in np.unique(keys):
            s, b, p = key.split("\x00")
            (med, mad), lvl = self._lookup(s, b, p)
            sel = keys == key
            denom = np.where(mad > 1e-6, mad, 1.0) if scale else 1.0
            out[sel] = (X[sel] - med) / denom
            levels[sel] = lvl
        np.clip(out, -50, 50, out=out)
        out[~np.isfinite(out)] = 0.0
        return (out, levels) if return_levels else out


class SourceSphering:
    """Per-source PCA whitening fitted on that source's normalised controls.

    Removes the covariance structure of 'typical variation' (TVN), so that
    directions that vary a lot among untreated wells are down-weighted.
    """

    def __init__(self, reg: float = 1.0, n_components: int | None = None) -> None:
        self.reg = reg
        self.n_components = n_components
        self.W: dict[str, np.ndarray] = {}
        self.mu: dict[str, np.ndarray] = {}
        self.W_global: np.ndarray | None = None
        self.mu_global: np.ndarray | None = None

    @staticmethod
    def _whitener(X: np.ndarray, reg: float, k: int | None):
        mu = X.mean(0)
        Xc = X - mu
        C = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
        d = np.diag(C).mean()
        ev, V = np.linalg.eigh(C + np.eye(C.shape[0]) * reg * max(d, 1e-6))
        order = ev.argsort()[::-1]
        ev, V = ev[order], V[:, order]
        if k is not None:
            ev, V = ev[:k], V[:, :k]
        return mu, V / np.sqrt(np.maximum(ev, 1e-8))

    def fit(self, Xc: np.ndarray, source: np.ndarray) -> "SourceSphering":
        self.mu_global, self.W_global = self._whitener(Xc, self.reg, self.n_components)
        for s in np.unique(source):
            sel = source == s
            if sel.sum() >= Xc.shape[1] + 10:
                self.mu[s], self.W[s] = self._whitener(Xc[sel], self.reg, self.n_components)
        return self

    def transform(self, X: np.ndarray, source: np.ndarray) -> np.ndarray:
        k = (self.n_components or X.shape[1])
        out = np.empty((len(X), k), dtype=np.float32)
        for s in np.unique(source):
            sel = source == s
            W = self.W.get(s, self.W_global)
            mu = self.mu.get(s, self.mu_global)
            out[sel] = ((X[sel] - mu) @ W).astype(np.float32)
        out[~np.isfinite(out)] = 0.0
        return out
