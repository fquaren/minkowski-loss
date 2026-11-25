"""Competing structural losses for the Study-1 comparison (research question 2).

Each loss here is an alternative to the Minkowski image loss as the auxiliary structural
term added to the mean squared error. They are wrapped in a common interface so the
trainer selects one by name and nothing else changes.

The wrapper exists because these losses do not share the Minkowski loss's signature. The
Minkowski loss compares a predicted field against precomputed gamma-curve targets; the
others compare two fields directly, and the optical-flow loss additionally needs the
coarse conditioning field. The wrapper also chooses the space each loss operates in:
scale-sensitive losses (spectral, structural similarity) run on the log-normalised field,
where the dynamic range is bounded and a handful of convective peaks cannot dominate,
while threshold-based losses (wet area, optical flow) run on physical intensities where
the drizzle threshold has its meaning.

Note on the spectral loss: with a deterministic backbone there is one prediction per
condition, so the ensemble term of the kernel score vanishes and the loss reduces exactly
to an L1 distance between Fourier magnitude spectra. That is a reasonable spectral
structural loss and a fair competitor, but it is not a proper scoring rule in this
setting -- the kernel-CRPS interpretation only applies when several members are supplied.
"""

from __future__ import annotations

import math
import os
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------------
# individual losses
# ----------------------------------------------------------------------------------
def hann2d(h: int, w: int, like: torch.Tensor) -> torch.Tensor:
    """Separable symmetric Hann taper, exactly zero on the four patch edges.

    The unwindowed FFT treats the patch as periodic, so the jump between opposite edges is
    broadband power; a loss on |rfft2| can then be lowered by spikes at the edges (EXPERIMENTS
    §3b). Tapering both fields to zero at the edges removes that route.
    """
    wy = torch.hann_window(h, periodic=False, dtype=like.dtype, device=like.device)
    wx = torch.hann_window(w, periodic=False, dtype=like.dtype, device=like.device)
    return wy[:, None] * wx[None, :]


class FFT2DKernelCRPSLoss(nn.Module):
    """Kernel-CRPS / energy-score style loss on Fourier magnitude spectra.

    With an ensemble dimension it is the energy score of the spectra; with a single
    prediction (deterministic backbone) the second term drops and it is a spectral L1.
    """

    def __init__(self, alpha: float = 1.0, eps: float = 1e-8, window: str | None = None):
        super().__init__()
        self.alpha = float(alpha)
        self.eps = float(eps)
        if window not in (None, "none", "hann"):
            raise ValueError(f"unknown spectral window {window!r}; expected none or hann")
        self.window = None if window == "none" else window

    def _to_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:                       # [B,C,H,W] -> [B,1,C,H,W], ensemble of one
            x = x[:, None, ...]
        if self.window == "hann":
            x = x * hann2d(x.shape[-2], x.shape[-1], x)
        mag = torch.abs(torch.fft.rfft2(x, dim=(-2, -1), norm="ortho"))
        return mag.flatten(start_dim=-3)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_f = self._to_features(pred)
        tgt_f = self._to_features(target)
        if pred_f.shape[0] != tgt_f.shape[0]:
            raise ValueError("batch size mismatch between pred and target")
        if pred_f.shape[-1] != tgt_f.shape[-1]:
            raise ValueError("feature size mismatch between pred and target")
        if tgt_f.shape[1] == 1 and pred_f.shape[1] > 1:
            tgt_f = tgt_f.expand(pred_f.shape[0], pred_f.shape[1], tgt_f.shape[2])

        diff = torch.abs(pred_f - tgt_f).clamp_min(self.eps)
        d1 = diff.pow(self.alpha).mean(dim=-1).pow(1.0 / self.alpha)
        term1 = d1.mean(dim=1)

        m = pred_f.shape[1]
        if m <= 1:
            return term1.mean()
        pdiff = torch.abs(pred_f[:, :, None, :] - pred_f[:, None, :, :]).clamp_min(self.eps)
        d2 = pdiff.pow(self.alpha).mean(dim=-1).pow(1.0 / self.alpha)
        return (term1 - 0.5 * d2.mean(dim=(1, 2))).mean()


class ImageSSIMLoss(nn.Module):
    """Structural similarity loss on [B, C, H, W] tensors with a fixed data range.

    The data range L is that of the space the loss runs in (1.0 for the log-normalised [0, 1]
    fields), as in standard SSIM. A per-sample range made c1, c2 tiny on mostly dry patches, and
    with eps = 1e-6 in the denominator a dry window scored SSIM ~ 0 even for a perfect prediction
    (a 0.465 floor, DECISIONS §16). c1, c2 > 0 keep the denominator positive, so no eps is needed.
    """

    def __init__(self, window_size: int = 11, k1: float = 0.01, k2: float = 0.03,
                 data_range: float = 1.0) -> None:
        super().__init__()
        if window_size <= 0 or window_size % 2 == 0:
            raise ValueError("window_size must be a positive odd integer")
        self.window_size = int(window_size)
        self.k1, self.k2, self.data_range = float(k1), float(k2), float(data_range)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError("pred and target must have identical shapes")
        c = pred.shape[1]
        kernel = pred.new_full((c, 1, self.window_size, self.window_size),
                               1.0 / (self.window_size**2))
        pad = self.window_size // 2
        mu_p = F.conv2d(pred, kernel, padding=pad, groups=c)
        mu_t = F.conv2d(target, kernel, padding=pad, groups=c)
        var_p = F.conv2d(pred * pred, kernel, padding=pad, groups=c) - mu_p.square()
        var_t = F.conv2d(target * target, kernel, padding=pad, groups=c) - mu_t.square()
        cov = F.conv2d(pred * target, kernel, padding=pad, groups=c) - mu_p * mu_t
        var_p = torch.clamp(var_p, min=0.0)
        var_t = torch.clamp(var_t, min=0.0)

        c1 = (self.k1 * self.data_range) ** 2
        c2 = (self.k2 * self.data_range) ** 2

        num = (2.0 * mu_p * mu_t + c1) * (2.0 * cov + c2)
        den = (mu_p.square() + mu_t.square() + c1) * (var_p + var_t + c2)
        ssim = num / den
        return torch.clamp((1.0 - ssim) * 0.5, min=0.0).mean()


class WeightedSoftWetAreaLoss(nn.Module):
    """Asymmetric soft wet/dry area agreement.

    The threshold must sit at the drizzle level of whichever space the loss runs in, and
    the temperature must be small relative to it, or every dry pixel is scored as half
    wet: sigmoid((0 - 0)/tau) = 0.5.
    """

    def __init__(self, threshold: float = 0.1, temperature: float = 0.05,
                 false_positive_weight: float = 1.0,
                 false_negative_weight: float = 1.0) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        self.threshold = float(threshold)
        self.temperature = float(temperature)
        self.fp_w = float(false_positive_weight)
        self.fn_w = float(false_negative_weight)

    def _soft_wet(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid((x - self.threshold) / self.temperature)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = self._soft_wet(pred) - self._soft_wet(target)
        fp, fn = torch.relu(diff), torch.relu(-diff)
        return (self.fp_w * fp.square() + self.fn_w * fn.square()).mean()


def _gaussian_blur2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return x
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k1 = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    k1 = k1 / k1.sum()
    kernel = torch.outer(k1, k1).view(1, 1, 2 * radius + 1, -1).expand(x.shape[1], 1, -1, -1)
    return F.conv2d(F.pad(x, (radius,) * 4, mode="replicate"), kernel, groups=x.shape[1])


def _shift_with_border(x: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
    _, _, h, w = x.shape
    padded = F.pad(x, (max(-dx, 0), max(dx, 0), max(-dy, 0), max(dy, 0)), mode="replicate")
    return padded[..., max(dy, 0): max(dy, 0) + h, max(dx, 0): max(dx, 0) + w]


class OpticalFlowConsistencyLoss(nn.Module):
    """Advection-consistency loss: warp the coarse conditioning field onto the target and
    use the result as a teacher for the prediction.

    A block-matching flow is estimated between the conditioning field and the target, so
    the teacher carries the target's displacement but the conditioning field's texture.
    The flow is obtained by an argmin over candidate shifts and is not differentiable;
    only the prediction-to-teacher term carries gradient, which is intended.

    Cost scales as (2 * search_radius + 1)^2 correlation volumes, so the defaults keep the
    search small and the matching is done on a downsampled field.
    """

    def __init__(self, x_dim: int, y_dim: int, patch_size: int = 21,
                 search_radius: int = 4, downsample: int = 4,
                 preprocess_sigma: float = 1.0, delta: float = 0.2,
                 mask_threshold: float | None = 0.05, loss_type: str = "huber",
                 rain_threshold: float = 0.1) -> None:
        super().__init__()
        self.x_dim, self.y_dim = int(x_dim), int(y_dim)
        self.patch_size = int(patch_size)
        self.search_radius = int(search_radius)
        self.downsample = int(downsample)
        self.preprocess_sigma = float(preprocess_sigma)
        self.delta = float(delta)
        self.mask_threshold = mask_threshold if mask_threshold is None else float(mask_threshold)
        self.loss_type = str(loss_type)
        self.rain_threshold = float(rain_threshold)
        yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, self.y_dim),
                                torch.linspace(-1.0, 1.0, self.x_dim), indexing="ij")
        self.register_buffer("_base_grid", torch.stack((xx, yy), -1).unsqueeze(0),
                             persistent=False)

    def _working_size(self):
        return max(1, self.y_dim // self.downsample), max(1, self.x_dim // self.downsample)

    def _prepare(self, frame: torch.Tensor) -> torch.Tensor:
        work = torch.log1p(frame.to(torch.float32).clamp_min(0.0))
        if self.downsample > 1:
            work = F.interpolate(work, size=self._working_size(), mode="bilinear",
                                 align_corners=False)
        return _gaussian_blur2d(work, self.preprocess_sigma)

    def _estimate_dense_flow(self, prev_frame, curr_frame):
        prev_w, curr_w = self._prepare(prev_frame), self._prepare(curr_frame)
        hh, ww = prev_w.shape[-2:]
        curr_rain = curr_frame.to(torch.float32)
        if curr_rain.shape[-2:] != (hh, ww):
            curr_rain = F.interpolate(curr_rain, size=(hh, ww), mode="bilinear",
                                      align_corners=False)
        rain_mask = curr_rain.ge(self.rain_threshold)

        costs, dxs, dys = [], [], []
        radius = self.patch_size // 2
        for dy in range(-self.search_radius, self.search_radius + 1):
            for dx in range(-self.search_radius, self.search_radius + 1):
                cost = (prev_w - _shift_with_border(curr_w, dx, dy)).square()
                if radius > 0:
                    cost = F.avg_pool2d(cost, self.patch_size, stride=1, padding=radius)
                costs.append(cost); dxs.append(dx); dys.append(dy)

        best = torch.cat(costs, dim=1).argmin(dim=1)
        dxl = torch.tensor(dxs, device=best.device, dtype=prev_w.dtype)
        dyl = torch.tensor(dys, device=best.device, dtype=prev_w.dtype)
        fx, fy = dxl[best].unsqueeze(1), dyl[best].unsqueeze(1)
        if rain_mask.shape != fx.shape:
            rain_mask = rain_mask.expand_as(fx)
        fx, fy = fx * rain_mask, fy * rain_mask
        if self.preprocess_sigma > 0:
            fx = _gaussian_blur2d(fx, self.preprocess_sigma) * rain_mask
            fy = _gaussian_blur2d(fy, self.preprocess_sigma) * rain_mask
        fx = F.interpolate(fx, size=(self.y_dim, self.x_dim), mode="bilinear",
                           align_corners=False) * (self.x_dim / ww)
        fy = F.interpolate(fy, size=(self.y_dim, self.x_dim), mode="bilinear",
                           align_corners=False) * (self.y_dim / hh)
        return fx, fy

    def _advect(self, field, fx, fy):
        base = self._base_grid.to(device=field.device, dtype=field.dtype)
        grid = torch.empty((field.shape[0], self.y_dim, self.x_dim, 2),
                           device=field.device, dtype=field.dtype)
        xs = 0.0 if self.x_dim <= 1 else 2.0 / (self.x_dim - 1)
        ys = 0.0 if self.y_dim <= 1 else 2.0 / (self.y_dim - 1)
        grid[..., 0] = base[..., 0] - fx[:, 0] * xs
        grid[..., 1] = base[..., 1] - fy[:, 0] * ys
        return F.grid_sample(field, grid, mode="bilinear", padding_mode="border",
                             align_corners=True).clamp_min(0.0)

    def forward(self, pred, target, reference=None):
        reference = target if reference is None else reference
        with torch.no_grad():
            try:
                fx, fy = self._estimate_dense_flow(reference.float(), target.float())
                teacher = self._advect(reference.float(), fx, fy).to(pred.dtype)
            except Exception as e:
                # The fallback turns the loss into plain L1 against the target, so it is counted
                # and reported (roadmap M4), never silent.
                self.n_fallback = getattr(self, "n_fallback", 0) + 1
                if self.n_fallback == 1:
                    warnings.warn(f"opticalflow: flow estimation failed ({e!r}); teacher = target "
                                  f"for this batch. Further fallbacks are counted in n_fallback.")
                teacher = target.to(pred.dtype)
        if self.loss_type == "l1":
            out = torch.abs(pred - teacher)
        elif self.loss_type == "huber":
            out = F.huber_loss(pred, teacher, reduction="none", delta=self.delta)
        else:
            raise ValueError(f"unsupported optical-flow loss_type: {self.loss_type}")
        if self.mask_threshold is not None:
            mask = teacher.gt(self.mask_threshold).logical_or(target > self.mask_threshold)
            out = out * mask.to(out.dtype)
        return out.mean()


class WeightedMSELoss(nn.Module):
    """MSE in network space with weights rising with the target intensity (Baselines v2, G1).

    A pixel whose target y (mm) lies in [u_k, u_{k+1}) of the threshold grid gets weight
    1 / P(Y >= u_k), the inverse exceedance frequency of its bin floor in the training
    sample (P = 1 below the first level, so dry pixels weigh 1). This is the "balanced MSE"
    of radar nowcasting with the weights derived from the hourly grid instead of set by hand.
    Constant weights give back the MSE.
    """

    def __init__(self, thresholds, exceed_frac):
        super().__init__()
        u = torch.as_tensor(thresholds, dtype=torch.float32)
        p = torch.as_tensor(exceed_frac, dtype=torch.float32)
        if u.shape != p.shape or not bool((p > 0).all()):
            raise ValueError("need one positive exceedance fraction per threshold")
        self.register_buffer("u", u)
        self.register_buffer("w", torch.cat([u.new_ones(1), 1.0 / p]))

    def forward(self, pred_norm, target_norm, target_phys):
        k = torch.bucketize(target_phys.float(), self.u, right=True)    # number of levels <= y
        return (self.w[k] * (pred_norm.float() - target_norm.float()).square()).mean()


def train_exceedance_fractions(config: dict, thresholds) -> np.ndarray:
    """P(Y >= u_j) per pixel, as the trainer samples the training list.

    From the store's area curves (gamma channel A, which counts pixels >= u_j) at the list's
    rows, weighted as the trainer's WeightedRandomSampler: wet patches (list p_max > 0.1)
    and dry patches each carry half the draws (wet_dry_ratio = 1).
    """
    import zarr
    rows, wet = [], []
    with open(config["TRAIN_METADATA_FILE"]) as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) in (4, 5):
                rows.append(int(parts[4]) if len(parts) == 5 else len(rows))
                wet.append(float(parts[3]) > 0.1)
    rows, wet = np.asarray(rows), np.asarray(wet)
    z = zarr.open(os.path.join(config["PREPROCESSED_DATA_DIR"], "preprocessed_dataset.zarr"), mode="r")
    g = z["train/gamma_targets"]
    if g.attrs.get("channels", "A").split(",")[0] != "A":
        raise ValueError("gamma channel 0 is not the area")
    nq = len(thresholds)
    A = np.empty((len(rows), nq), dtype=np.float64)
    step = 250_000                                   # read in slabs: the full array is ~400 MB
    order = np.argsort(rows)
    for s in range(0, len(rows), step):
        idx = order[s:s + step]
        lo, hi = rows[idx].min(), rows[idx].max() + 1
        A[idx] = g[lo:hi, 0, :nq][rows[idx] - lo]
    px = float(config.get("PIXEL_SIZE_KM", 2.0))
    frac = A / (int(config.get("PATCH_SIZE", 128)) ** 2 * px * px)
    if wet.all() or not wet.any():                   # one class only: the sampler draws uniformly
        return frac.mean(0)
    return 0.5 * frac[wet].mean(0) + 0.5 * frac[~wet].mean(0)


class PinballLoss(nn.Module):
    """Pinball (quantile) loss at level tau; its minimiser is the conditional tau-quantile.

    Run in network space: the quantile is equivariant under the monotone map to mm, so the
    minimiser is the same field, and the bounded range keeps the scale comparable to the MSE.
    """

    def __init__(self, tau: float = 0.95):
        super().__init__()
        if not 0.0 < tau < 1.0:
            raise ValueError("tau must lie in (0, 1)")
        self.tau = float(tau)

    def forward(self, pred, target):
        d = target.float() - pred.float()
        return torch.maximum(self.tau * d, (self.tau - 1.0) * d).mean()


class SoftFSSLoss(nn.Module):
    """Mean of (1 - FSS) over thresholds and windows, with a sigmoid exceedance for the prediction.

    FSS as src/evaluation/tail_metrics.FSSAccumulator (Roberts & Lean 2008): box-filtered
    exceedance fractions, sums pooled over the batch before the ratio. The prediction's
    indicator 1[x >= u] becomes sigmoid((x - u) / (T u)), a relative width so every level is
    resolved alike; the target keeps the hard indicator, so as T -> 0 the loss is exactly
    1 - FSS of the evaluation. A threshold with no exceedance in either field scores 0.
    """

    def __init__(self, thresholds, windows=(5, 11, 21), temperature: float = 0.1, eps: float = 1e-8,
                 hard_target: bool = True):
        super().__init__()
        self.hard_target = bool(hard_target)     # False: soft on both sides (member-to-member terms)
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        self.register_buffer("u", torch.as_tensor(thresholds, dtype=torch.float32).view(1, -1, 1, 1))
        self.windows = [int(w) for w in windows]
        if any(w % 2 == 0 for w in self.windows):
            raise ValueError("windows must be odd (centred box, as the evaluation's uniform_filter)")
        self.temperature, self.eps = float(temperature), float(eps)

    def forward(self, pred, target):
        soft = lambda x: torch.sigmoid((x.float() - self.u) / (self.temperature * self.u))
        sp = soft(pred)                                                              # [B,Q,H,W]
        st = (target.float() >= self.u).float() if self.hard_target else soft(target)
        out = []
        for w in self.windows:
            pf = F.avg_pool2d(sp, w, stride=1, padding=w // 2, count_include_pad=True)
            po = F.avg_pool2d(st, w, stride=1, padding=w // 2, count_include_pad=True)
            num = (pf - po).square().sum((0, 2, 3))
            den = (pf.square() + po.square()).sum((0, 2, 3))
            out.append(num / (den + self.eps))
        return torch.stack(out).mean()


def _diagram(f: np.ndarray, min_persistence: float):
    """Superlevel cubical persistence of f [H,W]: per dimension (0, 1) an int array [n, 2] of
    the (birth, death) pixels in C order, birth value >= death value. The essential H0 class
    (the global maximum) is paired with the global minimum."""
    import gudhi
    cc = gudhi.CubicalComplex(top_dimensional_cells=-f)
    cc.compute_persistence()
    reg, ess = cc.cofaces_of_persistence_pairs()
    h, w = f.shape
    to_c = lambda i: (i % h) * w + (i // h)          # gudhi indexes the cells in Fortran order
    flat = f.ravel()
    out = []
    for d in (0, 1):
        pr = to_c(reg[d]) if d < len(reg) and len(reg[d]) else np.zeros((0, 2), dtype=np.int64)
        if d == 0 and len(ess) and len(ess[0]):
            e = to_c(np.asarray(ess[0][:1]))
            pr = np.concatenate([pr, np.array([[e[0], int(np.argmin(flat))]])])
        pr = pr.reshape(-1, 2)
        keep = flat[pr[:, 0]] - flat[pr[:, 1]] > min_persistence
        out.append(pr[keep])
    return out


def _w2_matching(P: np.ndarray, T: np.ndarray):
    """Optimal partial matching for the squared 2-Wasserstein distance between diagrams.

    P [n,2], T [m,2] points (birth, death). Each point is matched to a point of the other
    diagram or to its projection on the diagonal (squared distance (b - d)^2 / 2). Returns
    (pi, tj) of matched index pairs and the unmatched indices of P and of T.
    """
    from scipy.optimize import linear_sum_assignment
    n, m = len(P), len(T)
    dP = 0.5 * (P[:, 0] - P[:, 1]) ** 2
    dT = 0.5 * (T[:, 0] - T[:, 1]) ** 2
    big = 1e18
    C = np.zeros((n + m, m + n))
    C[:n, :m] = ((P[:, None, :] - T[None, :, :]) ** 2).sum(-1)
    C[:n, m:] = big
    C[np.arange(n), m + np.arange(n)] = dP
    C[n:, :m] = big
    C[n + np.arange(m), np.arange(m)] = dT
    r, c = linear_sum_assignment(C)
    real = (r < n) & (c < m)
    return r[real], c[real], r[(r < n) & (c >= m)], c[(r >= n) & (c < m)]


class PersistentHomologyLoss(nn.Module):
    """Squared 2-Wasserstein distance between the H0 and H1 superlevel persistence diagrams of
    prediction and target, log1p(mm) fields, mean over the batch.

    Diagrams come from gudhi's cubical complex; the matching is fixed (no gradient) and the
    loss is a function of the prediction's values at its critical pixels, so the gradient
    moves only those pixels (the usual topology-loss construction). Features with
    persistence <= min_persistence are dropped from both diagrams. Runs on the CPU, one
    patch at a time.
    """

    def __init__(self, min_persistence: float = 0.05):
        super().__init__()
        self.min_persistence = float(min_persistence)

    def forward(self, pred, target):
        p = torch.log1p(pred.float().clamp_min(0.0))[:, 0]
        t = torch.log1p(target.float().clamp_min(0.0))[:, 0]
        pn, tn = p.detach().cpu().numpy(), t.cpu().numpy()
        total = p.new_zeros(())
        for b in range(p.shape[0]):
            pf, tf = p[b].reshape(-1), tn[b].ravel()
            for dp, dt in zip(_diagram(pn[b], self.min_persistence), _diagram(tn[b], self.min_persistence)):
                Pv = pn[b].ravel()[dp] if len(dp) else np.zeros((0, 2))
                Tv = tf[dt] if len(dt) else np.zeros((0, 2))
                pi, tj, pu, tu = _w2_matching(Pv, Tv)
                dpt = torch.as_tensor(dp, device=p.device)
                Pt = pf[dpt] if len(dp) else p.new_zeros((0, 2))
                Tt = torch.as_tensor(Tv, dtype=p.dtype, device=p.device)
                total = total + (Pt[pi] - Tt[tj]).square().sum()
                total = total + 0.5 * (Pt[pu, 0] - Pt[pu, 1]).square().sum()
                total = total + 0.5 * float(((Tv[tu, 0] - Tv[tu, 1]) ** 2).sum())
        return total / p.shape[0]


class QuantileMassMinkowskiLoss(nn.Module):
    """Deterministic Minkowski loss in the reward's quantile_mass form (DECISIONS §39, §41).

    The same features and weights as the FM reward (reward_finetune.reward_features): the
    area channel is the n_j-th largest predicted vs target value (log1p mm), with n_j the
    target's exceedance count at u_j, masked above the target maximum; perimeter and Euler
    keep the threshold form, weighted by (n_j + 1)^-1 normalised to mean 1. The distance
    is the threshold form's: trapezoid over log u / xi-range, summed over the three
    channels, mean over the batch, so only the features and weights differ.
    """

    def __init__(self, geom):
        super().__init__()
        self.geom = geom

    def forward(self, pred_phys, target_gamma_log, target_phys, anneal_factor: float = 1.0):
        from src.trainers.reward_finetune import reward_features
        if target_gamma_log.shape[1] != 3:
            raise ValueError("quantile_mass needs the 3-channel gamma target")
        if self.geom.target_prefix:
            target_gamma_log = target_gamma_log[..., :self.geom.xi.numel()]
        lg, tg, W = reward_features(self.geom, pred_phys.unsqueeze(0), target_gamma_log.float(),
                                    anneal_factor, "quantile_mass", target_phys)
        diff = W * (lg[0] - tg).abs()                                         # [B,3,Q]
        dist = torch.trapezoid(diff, self.geom.xi, dim=2) / self.geom.xi_range
        return (dist * self.geom.channel_weights).sum(dim=1).mean()


# ----------------------------------------------------------------------------------
# uniform interface for the trainer
# ----------------------------------------------------------------------------------
class StructuralLoss(nn.Module):
    """Adapter giving every structural loss one call signature.

    space: "norm" (log-normalised network space), "phys" (mm/h), or "both" (the loss takes
    pred_norm, target_norm, target_phys: network-space errors weighted by the intensity).
    """

    def __init__(self, fn: nn.Module, name: str, space: str,
                 needs_gamma: bool = False, needs_reference: bool = False,
                 needs_target_field: bool = False, needs_tail_set: bool = False):
        super().__init__()
        self.fn = fn
        self.name = name
        self.space = space
        self.needs_gamma = needs_gamma
        self.needs_reference = needs_reference
        self.needs_target_field = needs_target_field
        self.needs_tail_set = needs_tail_set    # eta: the trainer calls fn.refresh / fn.loss, not forward

    def forward(self, pred_norm, target_norm, pred_phys, target_phys,
                gamma_target=None, reference_phys=None, anneal_factor: float = 0.05):
        if self.needs_gamma:
            if self.needs_target_field:
                return self.fn(pred_phys, gamma_target, target_phys, anneal_factor=anneal_factor)
            return self.fn(pred_phys, gamma_target, anneal_factor=anneal_factor)
        if self.space == "both":
            return self.fn(pred_norm, target_norm, target_phys)
        pred = pred_phys if self.space == "phys" else pred_norm
        target = target_phys if self.space == "phys" else target_norm
        if self.needs_reference:
            return self.fn(pred, target, reference=reference_phys)
        return self.fn(pred, target)


def build_structural_loss(name: str, config: dict, device) -> StructuralLoss:
    """Construct the auxiliary structural loss named by STRUCTURAL_LOSS in the config.

    "minkowski" reproduces the existing behaviour exactly, so an unset key changes nothing.
    """
    name = (name or "minkowski").lower()
    drizzle = float(config.get("DRIZZLE_THRESHOLD", 0.1))
    patch = int(config.get("PATCH_SIZE", 128))

    if name == "minkowski":
        from src.losses.minkowski import AnalyticalMinkowskiLoss
        from src.utils import load_physical_thresholds, load_persistence_thresholds
        topo = config.get("TOPOLOGY_MODE", "euler")
        u = load_physical_thresholds(config)
        u_max = config.get("MINKOWSKI_MAX_THRESHOLD")       # R4: no threshold at or above the cut (§43)
        if u_max is not None:
            u = u[u < float(u_max)]
        fn = AnalyticalMinkowskiLoss(
            physical_thresholds=u,
            target_prefix=u_max is not None,
            quantile_levels=config.get("QUANTILE_LEVELS"),
            pixel_size_km=config.get("PIXEL_SIZE_KM", 2.0),
            topology_mode=topo,
            area_mode="ste",
            persistence_thresh_b0=(load_persistence_thresholds(config)[0]
                                   if topo == "b0" else 0.0),
            channel_weights=config.get("MINKOWSKI_CHANNEL_WEIGHTS", [1.0, 1.0, 1.0]),
        )
        form = config.get("MINKOWSKI_FORM", "threshold")
        tag = "" if u_max is None else f" [{len(u)} thresholds < {float(u_max):g}]"
        cw = config.get("MINKOWSKI_CHANNEL_WEIGHTS")
        tag += "" if cw is None or list(map(float, cw)) == [1.0, 1.0, 1.0] else f" [channels {list(map(float, cw))}]"
        if form == "quantile_mass":
            return StructuralLoss(QuantileMassMinkowskiLoss(fn), "minkowski (quantile_mass)" + tag, "phys",
                                  needs_gamma=True, needs_target_field=True).to(device)
        if form != "threshold":
            raise ValueError(f"unknown MINKOWSKI_FORM {form!r}")
        return StructuralLoss(fn, "minkowski" + tag, "phys", needs_gamma=True).to(device)

    if name == "spectral":
        win = config.get("SPECTRAL_WINDOW") or "none"
        fn = FFT2DKernelCRPSLoss(alpha=float(config.get("SPECTRAL_ALPHA", 1.0)), window=win)
        return StructuralLoss(fn, "spectral" + ("" if win == "none" else f" [{win} window]"), "norm").to(device)

    if name in ("wmse", "fss"):
        # The hourly grid, truncated below the cut as the Minkowski loss is (R4, DECISIONS §43).
        from src.utils import load_physical_thresholds
        u = load_physical_thresholds(config)
        u_max = config.get("MINKOWSKI_MAX_THRESHOLD")
        if u_max is not None:
            u = u[u < float(u_max)]
        tag = "" if u_max is None else f" [{len(u)} thresholds < {float(u_max):g}]"
        if name == "wmse":
            p = train_exceedance_fractions(config, u)
            print(f"[wmse] P(Y >= u) on {os.path.basename(config['TRAIN_METADATA_FILE'])}: "
                  + ", ".join(f"{a:g}:{b:.3g}" for a, b in zip(u, p)), flush=True)
            return StructuralLoss(WeightedMSELoss(u, p), "wmse" + tag, "both").to(device)
        windows = [int(w) for w in config.get("FSS_WINDOWS", [5, 11, 21])]
        temp = float(config.get("FSS_TEMPERATURE", 0.1))
        return StructuralLoss(SoftFSSLoss(u, windows, temp), f"fss [windows {windows}, T {temp:g}]" + tag,
                              "phys").to(device)

    if name == "quantile":
        tau = float(config.get("QUANTILE_TAU", 0.95))
        return StructuralLoss(PinballLoss(tau), f"quantile [tau {tau:g}]", "norm").to(device)

    if name == "ph":
        mp = float(config.get("PH_MIN_PERSISTENCE", 0.05))
        return StructuralLoss(PersistentHomologyLoss(mp), f"ph [min persistence {mp:g}]", "phys").to(device)

    if name == "ssim":
        fn = ImageSSIMLoss(window_size=int(config.get("SSIM_WINDOW", 11)))
        return StructuralLoss(fn, "ssim", "norm").to(device)

    if name == "wetarea":
        # Physical space: the threshold is the drizzle level in mm/h. The temperature is
        # half the threshold, so a dry pixel scores ~0.12 wet rather than 0.5.
        fn = WeightedSoftWetAreaLoss(
            threshold=drizzle,
            temperature=float(config.get("WETAREA_TEMPERATURE", 0.5 * drizzle)),
            false_positive_weight=float(config.get("WETAREA_FP_WEIGHT", 1.0)),
            false_negative_weight=float(config.get("WETAREA_FN_WEIGHT", 1.0)),
        )
        return StructuralLoss(fn, "wetarea", "phys").to(device)

    if name == "eta":
        from src.losses.eta import build_eta
        fn, desc = build_eta(config, device)
        return StructuralLoss(fn, "eta " + desc, "phys", needs_tail_set=True).to(device)

    if name == "opticalflow":
        fn = OpticalFlowConsistencyLoss(
            x_dim=patch, y_dim=patch,
            patch_size=int(config.get("OF_PATCH_SIZE", 21)),
            search_radius=int(config.get("OF_SEARCH_RADIUS", 4)),
            downsample=int(config.get("OF_DOWNSAMPLE", 4)),
            rain_threshold=drizzle,
            mask_threshold=float(config.get("OF_MASK_THRESHOLD", drizzle)),
        )
        return StructuralLoss(fn, "opticalflow", "phys", needs_reference=True).to(device)

    raise ValueError(
        f"unknown STRUCTURAL_LOSS {name!r}; expected one of: "
        "minkowski, spectral, ssim, wetarea, opticalflow, wmse, quantile, fss, ph, eta"
    )


# Study-1 training weights (lambda, the maximum after warm-up), chosen 2026-09-23. Each gives
# the auxiliary term the same share of the AdamW update as Minkowski has at its validated
# 1e-4 (active, at equilibrium, not hacking; DECISIONS §2), measured at the vanilla
# checkpoint with the checkpoint's own Adam second moments (tools/gradient_audit.py,
# eval_results/gradient_audit/2026-09-23; notes/gradient_audit.pdf appendix). They are the
# centres of the M4 bracket, not validated optima. SSIM must be recalibrated after its
# data-range/eps fix, which changes its gradient scale.
DEFAULT_STRUCTURAL_WEIGHTS = {
    "minkowski": 1e-4,     # validated working point; 1e-3 reward-hacks
    "spectral": 1e-1,      # Adam-matched 0.116 (was 5e-4: a bystander)
    "ssim": 2e-2,          # Adam-matched 0.0196 (was 1.6e-4: a bystander)
    "wetarea": 2e-2,       # Adam-matched 0.0198: already at the matched share
    "opticalflow": 2.5e-2,  # Adam-matched 0.0239 (was 4e-5: inert)
}


def resolve_structural_weight(config: dict, cli_weight=None) -> tuple:
    """The training weight for the configured STRUCTURAL_LOSS, and where it came from.

    Order: command line > config STRUCTURAL_LOSS_WEIGHTS[name] > (Minkowski only)
    MINKOWSKI_TARGET_WEIGHT > DEFAULT_STRUCTURAL_WEIGHTS[name]. MINKOWSKI_TARGET_WEIGHT is
    never applied to another loss: weights differ by orders of magnitude between losses.
    """
    name = (config.get("STRUCTURAL_LOSS") or "minkowski").lower()
    if cli_weight is not None:
        return float(cli_weight), "command line"
    table = config.get("STRUCTURAL_LOSS_WEIGHTS") or {}
    if name in table:
        return float(table[name]), "STRUCTURAL_LOSS_WEIGHTS"
    if name == "minkowski" and "MINKOWSKI_TARGET_WEIGHT" in config:
        return float(config["MINKOWSKI_TARGET_WEIGHT"]), "MINKOWSKI_TARGET_WEIGHT"
    if name in DEFAULT_STRUCTURAL_WEIGHTS:
        return DEFAULT_STRUCTURAL_WEIGHTS[name], "DEFAULT_STRUCTURAL_WEIGHTS"
    raise KeyError(f"no training weight known for structural loss {name!r}")

