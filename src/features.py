"""CellProfiler-style handcrafted features for a 5-channel Cell Painting crop.

Channels: 0=DNA 1=RNA 2=ER 3=AGP 4=Mito.
One feature vector per image; no cell segmentation beyond Otsu masks.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import skew, kurtosis
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.filters import threshold_otsu, sobel
from skimage.measure import label as cc_label, regionprops

CHANNELS = ("DNA", "RNA", "ER", "AGP", "Mito")
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "ASM", "correlation")
GLCM_DIST = (1, 3, 7)
GRAN_SIGMAS = (1.0, 2.0, 4.0, 8.0, 16.0)
LBP_P, LBP_R = 8, 1
GLCM_LEVELS = 32


def _intensity(x: np.ndarray) -> tuple[list[float], list[str]]:
    v = x.ravel().astype(np.float32)
    qs = np.percentile(v, [1, 5, 10, 25, 50, 75, 90, 95, 99])
    mu = float(v.mean())
    med = float(qs[4])
    mad = float(np.median(np.abs(v - med)))
    f = [mu, float(v.std()), med, mad, *map(float, qs[[0, 1, 2, 3, 5, 6, 7, 8]]),
         float(v.min()), float(v.max()), float(skew(v)), float(kurtosis(v)),
         float(v.sum() / 1e6), float((x == 255).mean()), float((x == 0).mean()),
         float(qs[8] - qs[0])]
    n = ["mean", "std", "median", "mad", "p1", "p5", "p10", "p25", "p75", "p90",
         "p95", "p99", "min", "max", "skew", "kurt", "integrated", "frac_sat",
         "frac_zero", "p99_m_p1"]
    return f, n


def _texture(x: np.ndarray) -> tuple[list[float], list[str]]:
    q = (x.astype(np.uint16) * GLCM_LEVELS // 256).astype(np.uint8)
    g = graycomatrix(q, distances=list(GLCM_DIST), angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                     levels=GLCM_LEVELS, symmetric=True, normed=True)
    f, n = [], []
    for p in GLCM_PROPS:
        vals = graycoprops(g, p)                      # (n_dist, n_angle)
        m = np.nan_to_num(vals.mean(axis=1))
        for d, v in zip(GLCM_DIST, m):
            f.append(float(v)); n.append(f"glcm_{p}_d{d}")
    return f, n


def _granularity(xf: np.ndarray) -> tuple[list[float], list[str]]:
    """Difference-of-Gaussians energy spectrum: texture scale distribution."""
    f, n = [], []
    prev = ndi.gaussian_filter(xf, GRAN_SIGMAS[0])
    tot = float(np.abs(xf).mean()) + 1e-6
    for s in GRAN_SIGMAS[1:]:
        cur = ndi.gaussian_filter(xf, s)
        f.append(float(np.abs(prev - cur).mean() / tot)); n.append(f"gran_s{s:g}")
        prev = cur
    f.append(float(np.abs(xf - ndi.gaussian_filter(xf, GRAN_SIGMAS[0])).mean() / tot))
    n.append("gran_hp")
    return f, n


def _edges(xf: np.ndarray) -> tuple[list[float], list[str]]:
    s = sobel(xf)
    return ([float(s.mean()), float(s.std()), float(np.percentile(s, 90))],
            ["sobel_mean", "sobel_std", "sobel_p90"])


def _lbp(x: np.ndarray) -> tuple[list[float], list[str]]:
    l = local_binary_pattern(x, LBP_P, LBP_R, method="uniform")
    h, _ = np.histogram(l, bins=LBP_P + 2, range=(0, LBP_P + 2), density=True)
    return [float(v) for v in h], [f"lbp_{i}" for i in range(LBP_P + 2)]


def _shape(mask: np.ndarray, tag: str) -> tuple[list[float], list[str]]:
    """Object-level morphology of an Otsu foreground mask."""
    names = ["n_obj", "fg_frac", "area_mean", "area_std", "area_med", "area_max",
             "ecc_mean", "solidity_mean", "extent_mean", "perim_mean",
             "eqdiam_mean", "axratio_mean", "formfactor_mean", "area_total"]
    names = [f"{tag}_{n}" for n in names]
    lab = cc_label(mask)
    props = [p for p in regionprops(lab) if p.area >= 20]
    if not props:
        return [0.0] * len(names), names
    a = np.array([p.area for p in props], dtype=np.float32)
    ecc = np.array([p.eccentricity for p in props], dtype=np.float32)
    sol = np.array([p.solidity for p in props], dtype=np.float32)
    ext = np.array([p.extent for p in props], dtype=np.float32)
    per = np.array([p.perimeter for p in props], dtype=np.float32)
    eqd = np.array([p.equivalent_diameter_area for p in props], dtype=np.float32)
    rat = np.array([p.axis_major_length / max(p.axis_minor_length, 1e-3) for p in props], dtype=np.float32)
    ff = 4 * np.pi * a / np.maximum(per ** 2, 1e-3)
    f = [float(len(props)), float(mask.mean()), float(a.mean()), float(a.std()),
         float(np.median(a)), float(a.max()), float(ecc.mean()), float(sol.mean()),
         float(ext.mean()), float(per.mean()), float(eqd.mean()), float(rat.mean()),
         float(ff.mean()), float(a.sum() / mask.size)]
    return f, names


def _otsu_mask(x: np.ndarray, min_sep: float = 0.0) -> np.ndarray:
    """Otsu foreground. With min_sep > 0, a tile whose two Otsu classes sit closer
    than `min_sep` background standard deviations is treated as having no objects
    rather than thresholding noise -- the guard the leaderboard's top entry uses.
    The default of 0 keeps the original behaviour, so features extracted before
    this existed stay reproducible."""
    try:
        if x.max() == x.min():
            return np.zeros(x.shape, dtype=bool)
        t = threshold_otsu(x)
    except Exception:
        return np.zeros(x.shape, dtype=bool)
    if min_sep > 0:
        lo, hi = x[x <= t], x[x > t]
        if lo.size < 2 or hi.size < 1:
            return np.zeros(x.shape, dtype=bool)
        sd = float(lo.std())
        if sd <= 1e-6 or (float(hi.mean()) - float(lo.mean())) < min_sep * sd:
            return np.zeros(x.shape, dtype=bool)
    m = x > t
    return ndi.binary_fill_holes(ndi.binary_opening(m, np.ones((3, 3))))


def _spots(xf: np.ndarray) -> tuple[list[float], list[str]]:
    """Punctate-object count and strength from a difference-of-Gaussians map.

    Organelle stains respond to many compounds by going from diffuse to punctate
    (or the reverse), which whole-image moments see only as a small change in
    kurtosis. Counting local maxima of a band-pass filtered channel measures it
    directly.
    """
    # note: train_baseline.prep log1p-transforms heavy-tailed columns by name and
    # does not match "spot_n", which is a count and would qualify. Left alone so the
    # 438-feature results in NOTES.md stay reproducible; worth 3 of 438 columns.
    bp = ndi.gaussian_filter(xf, 1.0) - ndi.gaussian_filter(xf, 3.0)
    sd = float(bp.std())
    if sd <= 1e-6:
        return [0.0, 0.0, 0.0], ["spot_n", "spot_amp", "spot_frac"]
    peak = (bp >= ndi.maximum_filter(bp, size=5)) & (bp > 3.0 * sd)
    n = int(peak.sum())
    return ([float(n) / (xf.size / 1e4), float(bp[peak].mean() / sd) if n else 0.0,
             float((bp > 3.0 * sd).mean())],
            ["spot_n", "spot_amp", "spot_frac"])


def _compartments(img: np.ndarray, nuc: np.ndarray,
                  otsu_min_sep: float) -> tuple[list[float], list[str]]:
    """Where each stain sits, not just how much of it there is.

    Cell Painting reads a compound off the redistribution of a stain between
    compartments: Mito moving out of the perinuclear region, ER condensing, AGP
    collecting at the membrane. Whole-image moments are blind to all of it, and
    the only compartment this file had was inside-vs-outside the nuclear mask.

    The cell body is Otsu on the sum of the four non-DNA channels, as the rank-1
    entry segments it. Cytoplasm is the cell minus the nuclei and the ring is a
    4-pixel dilation of the nuclei outside them, which is where mitochondrial
    and ER phenotypes show first. For each channel, `fracint` is the share of
    that channel's whole integrated intensity that falls inside the compartment,
    so it is a redistribution measure rather than another brightness measure.
    """
    body = img[:, :, 1:].astype(np.float32).sum(2)
    b8 = np.clip(body / max(body.max(), 1e-6) * 255.0, 0, 255).astype(np.uint8)
    cell = _otsu_mask(b8, otsu_min_sep)
    cyto = cell & ~nuc
    ring = ndi.binary_dilation(nuc, np.ones((9, 9))) & ~nuc
    comp = {"nuc": nuc, "cell": cell, "cyto": cyto, "ring": ring}

    f, n = [], []
    for cname, m in comp.items():
        f.append(float(m.mean())); n.append(f"comp_{cname}_frac")
    for ci, chan in enumerate(CHANNELS):
        xf = img[:, :, ci].astype(np.float32)
        tot = float(xf.sum()) + 1e-6
        for cname, m in comp.items():
            if m.any():
                v = xf[m]
                f.extend([float(v.mean()), float(np.median(v)),
                          float(np.percentile(v, 90)), float(v.sum() / tot)])
            else:
                f.extend([0.0, 0.0, 0.0, 0.0])
            n.extend([f"comp_{cname}_{chan}_{k}"
                      for k in ("mean", "med", "p90", "fracint")])
    vals, nn = _shape(cell, "shape_CELL")
    f.extend(vals); n.extend(nn)

    # how far apart the nuclei are: confluence and cell-cycle arrest both move it
    lab = cc_label(nuc)
    cen = np.array([p.centroid for p in regionprops(lab) if p.area >= 20],
                   dtype=np.float32)
    if len(cen) >= 2:
        d = np.sqrt(((cen[:, None] - cen[None]) ** 2).sum(-1))
        np.fill_diagonal(d, np.inf)
        nnd = d.min(1)
        f.extend([float(nnd.mean()), float(nnd.std())])
    else:
        f.extend([0.0, 0.0])
    n.extend(["nuc_nnd_mean", "nuc_nnd_std"])
    return f, n


def feature_names(compartments: bool = False) -> list[str]:
    """Names in the exact order compute_features emits them."""
    dummy = np.zeros((32, 32, 5), dtype=np.uint8)
    dummy[8:24, 8:24, :] = 200
    _, names = compute_features(dummy, with_names=True, compartments=compartments)
    return names


def compute_features(img: np.ndarray, with_names: bool = False,
                     otsu_min_sep: float = 0.0, compartments: bool = False):
    """img: (H, W, 5) uint8 -> 1-D float32 feature vector.

    `compartments` appends the compartment-resolved block at the end, so the
    first 323 values stay exactly what they were and the averaged 500px feature
    file keeps its meaning.
    """
    f: list[float] = []
    n: list[str] = []
    masks = {}
    for ci, cname in enumerate(CHANNELS):
        x = img[:, :, ci]
        xf = x.astype(np.float32)
        dead = x.max() == x.min()
        for fn, args in ((_intensity, (x,)), (_texture, (x,)), (_granularity, (xf,)),
                         (_edges, (xf,)), (_lbp, (x,))):
            if dead:
                _, nn = fn(*((np.zeros_like(x) + 1,) if fn is not _granularity
                             else (np.zeros_like(xf) + 1,)))
                vals = [0.0] * len(nn)
            else:
                vals, nn = fn(*args)
            f.extend(vals); n.extend(f"{cname}_{m}" for m in nn)
        f.append(float(dead)); n.append(f"{cname}_dead")
        if cname in ("DNA", "AGP"):
            masks[cname] = _otsu_mask(x, otsu_min_sep) if not dead else np.zeros(x.shape, bool)

    # object morphology for the nucleus (DNA) and cell-body proxy (AGP)
    for tag in ("DNA", "AGP"):
        vals, nn = _shape(masks[tag], f"shape_{tag}")
        f.extend(vals); n.extend(nn)

    # intensity inside vs outside the nuclear mask, per channel
    nuc = masks["DNA"]
    nn_frac = nuc.mean()
    for ci, cname in enumerate(CHANNELS):
        xf = img[:, :, ci].astype(np.float32)
        if 0.001 < nn_frac < 0.999:
            i_in = float(xf[nuc].mean()); i_out = float(xf[~nuc].mean())
        else:
            i_in = i_out = float(xf.mean())
        f.extend([i_in, i_out, i_in / (i_out + 1e-3)])
        n.extend([f"nucmask_{cname}_in", f"nucmask_{cname}_out", f"nucmask_{cname}_ratio"])

    # cross-channel colocalisation
    flat = img.reshape(-1, img.shape[-1]).astype(np.float32)
    for a in range(len(CHANNELS)):
        for b in range(a + 1, len(CHANNELS)):
            va, vb = flat[:, a], flat[:, b]
            sa, sb = va.std(), vb.std()
            r = float(((va - va.mean()) * (vb - vb.mean())).mean() / (sa * sb)) if sa > 1e-6 and sb > 1e-6 else 0.0
            f.append(r); n.append(f"corr_{CHANNELS[a]}_{CHANNELS[b]}")

    if compartments:
        for ci, chan in enumerate(CHANNELS):
            vals, nn = _spots(img[:, :, ci].astype(np.float32))
            f.extend(vals); n.extend(f"{chan}_{m}" for m in nn)
        vals, nn = _compartments(img, masks["DNA"], otsu_min_sep)
        f.extend(vals); n.extend(nn)

    out = np.asarray(f, dtype=np.float32)
    out[~np.isfinite(out)] = 0.0
    return (out, n) if with_names else out
