#!/usr/bin/env python
"""Tail-aware extreme-event evaluation: one row of the in-distribution / o.o.d. table.

Runs the same protocol for every model class so the rows are comparable:

    bicubic   -- the interpolated low-resolution input (no learning)
    backbone  -- deterministic LogSpaceResidualUNet (vanilla or Minkowski-trained)
    fm        -- flow-matching residual model on top of a frozen backbone

and reports RMSE_ext, FSS at high thresholds, RAPSD log-distance, Minkowski distance,
GPD shape-parameter error and return-level bias, plus two diagnostics that the headline
metrics are blind to: directional anisotropy (the radially averaged spectrum integrates
over direction) and the patch-peak ratio (SAL A compares domain means, not maxima).

Both diagnostics exist because a structural loss can be satisfied by grid-aligned
filamentary textures that improve SAL S, isoperimetric violation and RAPSD while badly
over-shooting peak intensity. Report them alongside any structural claim.

Usage:
  python scripts/evaluate/eval_extremes.py config.yaml --model bicubic
  python scripts/evaluate/eval_extremes.py config.yaml --model backbone \
      --checkpoint runs/sr_analytical/<run>/unet_best.pth --variant minkowski
  python scripts/evaluate/eval_extremes.py config.yaml --model fm \
      --fm_checkpoint runs/sr_flow_matching/<run>/fm_best.pth \
      --backbone runs/sr_analytical/<run>/unet_best.pth --ensemble 16
"""

import argparse
import json
import os

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils import (
    load_config, load_scaler_val, load_physical_thresholds, load_persistence_thresholds,
)
from src.models.unet import LogSpaceResidualUNet
from src.models.flow_matching import FlowMatching
from src.data.datasets import DeterministicSRDataset
from src.losses.minkowski import AnalyticalMinkowskiLoss
from src.evaluation.training_metrics import compute_radial_power_spectrum, loghann_radial_power_spectrum
from src.evaluation.extreme_metrics import sal, crps_ensemble
from src.evaluation.conditioning import case_scores, member_case_scores, twcrps_ensemble
from src.evaluation.day_block import DayRecord, parse_leave_out, processing_days
from src.evaluation.tail_metrics import (
    FSSAccumulator, POTAccumulator, gpd_comparison, directional_anisotropy, peak_ratio, threshold_stats,
)

_META = {"test": "TEST_METADATA_FILE", "validation": "VAL_METADATA_FILE",
         "val": "VAL_METADATA_FILE", "train": "TRAIN_METADATA_FILE",
         "nimbus": "NIMBUS_METADATA_FILE"}         # R3 / R5 (DECISIONS §43); store group `nimbus`


def _load_sigma(config, device):
    """Resolve sigma_r exactly as the flow-matching trainer does (config -> map -> json)."""
    if config.get("FM_USE_RESIDUAL_MAP", False):
        path = config.get("FM_RESIDUAL_STD_PATH",
                          os.path.join(config["PREPROCESSED_DATA_DIR"], "residual_std.npy"))
        t = torch.from_numpy(np.load(path).astype(np.float32)).to(device).clamp_min(1e-3)
        return t.unsqueeze(0), f"per-pixel map {path}"
    if "FM_RESIDUAL_SCALE" in config and config["FM_RESIDUAL_SCALE"] is not None:
        v = float(config["FM_RESIDUAL_SCALE"])
        return v, f"config FM_RESIDUAL_SCALE={v:.4g}"
    sp = os.path.join(config["PREPROCESSED_DATA_DIR"], "residual_stats.json")
    if os.path.exists(sp):
        with open(sp) as f:
            v = float(json.load(f)["sigma_r_scalar"])
        return v, f"residual_stats.json sigma_r_scalar={v:.4g}"
    return 1.0, "DEFAULT 1.0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--model", required=True, choices=["bicubic", "backbone", "fm"])
    ap.add_argument("--checkpoint", default=None, help="backbone checkpoint (--model backbone)")
    ap.add_argument("--fm_checkpoint", default=None, help="flow-matching checkpoint (--model fm)")
    ap.add_argument("--backbone", default=None, help="frozen backbone for --model fm")
    ap.add_argument("--split", default="test", choices=list(_META))
    ap.add_argument("--ensemble", type=int, default=16, help="ensemble size (--model fm)")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--sampler", default=None)
    ap.add_argument("--extreme_pct", type=float, default=99.0)
    ap.add_argument("--pot_threshold", type=float, default=None,
                    help="POT threshold in mm/h; default = the third-highest PHYSICAL_THRESHOLD (31 on the current grid)")
    ap.add_argument("--fss_thresholds", type=float, nargs="+", default=None,
                    help="mm/h; default = the top three PHYSICAL_THRESHOLDS")
    ap.add_argument("--fss_windows", type=int, nargs="+", default=[1, 5, 11, 21])
    ap.add_argument("--rl_lambdas", type=float, nargs="+", default=[10.0, 100.0, 1000.0],
                    help="return levels at these expected exceedance counts")
    ap.add_argument("--max_batches", type=int, default=None)
    ap.add_argument("--bootstrap", type=int, default=0,
                    help="B day-block bootstrap replicates for 95%% intervals of the table columns "
                         "(DECISIONS §32); 0 = off")
    ap.add_argument("--leave_out", nargs="*", default=None,
                    help="leave-period-out variants: YYYYMMDD-YYYYMMDD ranges or @file of days")
    ap.add_argument("--gauge_pixels", default=None,
                    help="CSV station,row,col (radar-grid pixel): write prediction and target at every station "
                         "inside an evaluated tile to gauge_pixels.csv.gz (DECISIONS §43, C3)")
    ap.add_argument("--qm", default=None,
                    help="quantile-map table (scripts/evaluate/quantile_map.py fit): applied to the "
                         "prediction, or to every FM member, before any metric (Baselines v2)")
    ap.add_argument("--qm_hist", default=None,
                    help="write the pooled pixel histograms of prediction (FM: member 0) and target to "
                         "this .npz, the input of quantile_map.py fit")
    ap.add_argument("--tag", default=None, help="row label; defaults to --model")
    ap.add_argument("--output_dir", default="eval_results/extremes")
    args = ap.parse_args()

    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = args.tag or args.model
    out_dir = os.path.join(args.output_dir, tag)
    os.makedirs(out_dir, exist_ok=True)
    print(f"[eval] model={args.model} tag={tag} -> {out_dir}")

    scaler_val = load_scaler_val(config)
    max_val = torch.tensor(scaler_val, device=device, dtype=torch.float32)
    pixel_km = float(config.get("PIXEL_SIZE_KM", 2.0))
    topo_mode = config.get("TOPOLOGY_MODE", "euler")
    u_phys = load_physical_thresholds(config)
    fss_thr = args.fss_thresholds or [float(u) for u in u_phys[-4:-1]]
    pot_u = args.pot_threshold if args.pot_threshold is not None else float(u_phys[-3])
    print(f"[eval] FSS thresholds {fss_thr} mm/h, windows {args.fss_windows}; POT u={pot_u} mm/h")

    with open(config["DEM_STATS"]) as f:
        d = json.load(f)
    dem_stats = (float(d["dem_mean"]), float(d["dem_std"]))

    # ---- models -----------------------------------------------------------------
    backbone = fm = None
    sigma, sigma_src = 1.0, "n/a"
    if args.model in ("backbone", "fm"):
        bpath = args.checkpoint if args.model == "backbone" else (
            args.backbone or config.get("BACKBONE_CHECKPOINT"))
        if bpath is None:
            raise SystemExit("a backbone checkpoint is required for this model")
        backbone = LogSpaceResidualUNet(in_channels=2, out_channels=1).to(device)
        backbone.load_state_dict(torch.load(bpath, map_location=device)["model_state_dict"])
        backbone.eval()
        print(f"[eval] backbone: {bpath}")
    if args.model == "fm":
        if args.fm_checkpoint is None:
            raise SystemExit("--fm_checkpoint is required for --model fm")
        sigma, sigma_src = _load_sigma(config, device)
        print(f"[eval] residual scale sigma_r: {sigma_src}")
        cond_on_mean = config.get("FM_CONDITION_ON_MEAN", True)
        _kw = dict(in_channels=1, c_in_condition=3 if cond_on_mean else 2,
                   time_scale=config.get("FM_TIME_SCALE", 1000.0), device=str(device))
        import inspect as _inspect
        if "prior" in _inspect.signature(FlowMatching.__init__).parameters:
            _kw["prior"] = config.get("FM_PRIOR", "gaussian")
            _kw["prior_nu"] = config.get("FM_PRIOR_NU", 5.0)
        fm = FlowMatching(**_kw).to(device)
        fm.load_state_dict(torch.load(args.fm_checkpoint, map_location=device)["model_state_dict"])
        fm.eval()
        steps = args.steps or config.get("FM_SAMPLE_STEPS", 16)
        sampler = args.sampler or config.get("FM_SAMPLER", "heun")
        print(f"[eval] fm: {args.fm_checkpoint} ({sampler}, {steps} steps, M={args.ensemble})")

    thresh_b0 = load_persistence_thresholds(config)[0] if topo_mode == "b0" else 0.0
    geom_fn = AnalyticalMinkowskiLoss(
        physical_thresholds=u_phys, pixel_size_km=pixel_km, topology_mode=topo_mode,
        area_mode="ste", persistence_thresh_b0=thresh_b0,
    ).to(device)

    ds = DeterministicSRDataset(config["PREPROCESSED_DATA_DIR"], config[_META[args.split]],
                                dem_stats, scaler_val, split=args.split, topology_mode=topo_mode)
    loader = DataLoader(ds, batch_size=config.get("BATCH_SIZE", 128), shuffle=False,
                        num_workers=config.get("NUM_WORKERS", 4), pin_memory=False,
                        multiprocessing_context="spawn")

    def decode(y):
        return torch.relu(torch.expm1(torch.clamp(y, 0.0, 1.0) * max_val))

    qm = None
    if args.qm:
        from src.evaluation.quantile_map import QuantileMap
        qm = QuantileMap.load(args.qm)
        print(f"[eval] quantile mapping: {args.qm} (top ratio {qm.ratio:.3f})")
    if args.qm_hist:
        from src.evaluation.quantile_map import LogHistogram
        qh_pred, qh_obs = LogHistogram(), LogHistogram()
    post = qm if qm is not None else (lambda x: x)

    fss = FSSAccumulator(fss_thr, args.fss_windows)
    pot_p, pot_o = POTAccumulator(pot_u), POTAccumulator(pot_u)
    rec = DayRecord(list(fss._num), pot_u) if (args.bootstrap or args.leave_out) else None
    mse_i, tmax_i, S_i, A_i, L_i, aniso_i, pk_i, crps_i = [], [], [], [], [], [], [], []
    mink_sum, nb = 0.0, 0
    spec_i = []
    # DECISIONS §43: input-conditioned selection, false alarms, twCRPS (all at the POT level)
    cmax_i, pmax_i, pexc_i, nexc_p_i, nexc_o_i, tw_i = [], [], [], [], [], []
    gauge_rows, stations_by_tile, n_seen = [], {}, 0
    if args.gauge_pixels:
        import pandas as pd
        gp = pd.read_csv(args.gauge_pixels)
        P = int(config.get("PATCH_SIZE", 128))
        for (ty, tx) in {(m[1], m[2]) for m in ds.metadata}:
            s = gp[(gp.row >= ty) & (gp.row < ty + P) & (gp.col >= tx) & (gp.col < tx + P)]
            if len(s):
                stations_by_tile[(ty, tx)] = list(zip(s.station, s.row - ty, s.col - tx))
    # main table (DECISIONS §47): every tail score per member, so an FM row averages over its M members
    mpmax_i, mnexc_i, mmae_i, emae_i, fss_m, maniso = [], [], [], [], None, None
    gamma_hat, gamma_tgt = [], []   # per-patch functionals, as eval_backbone.py saves them
    rapsd_p = rapsd_o = None
    lh_p = lh_o = None   # spectrum in the spectral loss's space (log1p, Hann), same single field as rapsd
    # m(t), c(t) per field (G4, Chang & Sapsis SI eqs. 12-13): the threshold grid continued two steps above its
    # top (ratio ~1.58), so the levels above the 50.1 cut are 50.1, 79, 125, 198
    ts_levels = [float(u) for u in u_phys] + [125.0, 198.0]
    ts_mp_i, ts_cp_i, ts_mo_i, ts_co_i = [], [], [], []

    with torch.no_grad():
        for bi, (X, Y, Ygamma) in enumerate(tqdm(loader, desc=f"extremes[{tag}]")):
            if args.max_batches is not None and bi >= args.max_batches:
                break
            X, Y, Ygamma = X.to(device), Y.to(device), Ygamma.to(device)
            target = decode(Y[:, 0:1])

            if args.model == "bicubic":
                pred = post(decode(X[:, 0:1]))        # channel 0 is the interpolated input
            elif args.model == "backbone":
                pred = post(decode(backbone(X)[:, 0:1]))
            else:
                mu = backbone(X)
                cond = torch.cat([X, mu[:, 0:1]], dim=1) if cond_on_mean else X
                members = []
                for _ in range(args.ensemble):
                    r = fm.sample(cond, n_steps=steps, method=sampler, in_channels=1)
                    members.append(post(decode(mu[:, 0:1] + sigma * r)))
                ens = torch.stack(members, 0)          # [M,B,1,H,W]
                crps_i.append(crps_ensemble(ens[:, :, 0].cpu().numpy(),
                                            target[:, 0].cpu().numpy()).mean(axis=(1, 2)))
                pred = ens[0]                          # arbitrary member for structure
                pred_mean = ens.mean(0)
                mse_i.append(((pred_mean - target) ** 2).mean(dim=(1, 2, 3)).cpu().numpy())
                tw_i.append(twcrps_ensemble(ens[:, :, 0].cpu().numpy(), target[:, 0].cpu().numpy(),
                                            pot_u).mean(axis=(1, 2)))
                pexc_i.append((ens.amax(dim=(2, 3, 4)) >= pot_u).float().mean(0).cpu().numpy())

            if args.model != "fm":
                mse_i.append(((pred - target) ** 2).mean(dim=(1, 2, 3)).cpu().numpy())
                tw_i.append(twcrps_ensemble(pred[None, :, 0].cpu().numpy(), target[:, 0].cpu().numpy(),
                                            pot_u).mean(axis=(1, 2)))
                pexc_i.append((pred.amax(dim=(1, 2, 3)) >= pot_u).float().cpu().numpy())
            cmax_i.append(decode(X[:, 0:1]).amax(dim=(1, 2, 3)).cpu().numpy())
            pmax_i.append(pred.amax(dim=(1, 2, 3)).cpu().numpy())
            nexc_p_i.append((pred >= pot_u).sum(dim=(1, 2, 3)).cpu().numpy())
            nexc_o_i.append((target >= pot_u).sum(dim=(1, 2, 3)).cpu().numpy())

            tmax_i.append(target.amax(dim=(1, 2, 3)).cpu().numpy())
            mink_sum += geom_fn(pred, Ygamma, anneal_factor=0.05).item(); nb += 1
            a_, p_, t_ = geom_fn._functionals(pred, anneal_factor=0.05)   # fm: the same single member
            gamma_hat.append(torch.stack([a_, p_, t_], dim=1).cpu().numpy())   # raw [B,3,Q]
            gamma_tgt.append(Ygamma.cpu().numpy())                             # signed-log [B,3,Q]
            rp_b = compute_radial_power_spectrum(pred)          # [B,K]
            ro_b = compute_radial_power_spectrum(target)
            # Per-sample log-spectral distance, kept for the perception-distortion cloud.
            # For --model fm this is a single ensemble member (as `pred` is), not the
            # ensemble mean, which is the right perception reference; the distortion axis
            # `mse` is the ensemble mean. The batch means below are unchanged, so
            # rapsd_log_distance is untouched.
            spec_i.append((torch.log(rp_b + 1e-12) - torch.log(ro_b + 1e-12))
                          .abs().mean(dim=-1).cpu().numpy())
            rp, ro = rp_b.mean(0), ro_b.mean(0)
            rapsd_p = rp if rapsd_p is None else rapsd_p + rp
            rapsd_o = ro if rapsd_o is None else rapsd_o + ro
            lp, lo = loghann_radial_power_spectrum(pred).mean(0), loghann_radial_power_spectrum(target).mean(0)
            lh_p = lp if lh_p is None else lh_p + lp
            lh_o = lo if lh_o is None else lh_o + lo

            pp = pred.squeeze(1).cpu().numpy()
            tt = target.squeeze(1).cpu().numpy()
            if args.qm_hist:
                qh_pred.update(pp); qh_obs.update(tt)
            mem = ens[:, :, 0] if args.model == "fm" else pred[None, :, 0]     # [M,B,H,W]
            mpmax_i.append(mem.amax(dim=(2, 3)).cpu().numpy())
            mnexc_i.append((mem >= pot_u).sum(dim=(2, 3)).cpu().numpy())
            mmae_i.append((mem - target[None, :, 0]).abs().mean(dim=(2, 3)).cpu().numpy())
            emae_i.append((mem.mean(0) - target[:, 0]).abs().mean(dim=(1, 2)).cpu().numpy())
            mem_np = mem.cpu().numpy()
            if fss_m is None:
                fss_m = [FSSAccumulator([pot_u], [11]) for _ in mem_np]
                maniso = [[] for _ in mem_np]
            ts_b = [threshold_stats(mem_np[m], ts_levels) for m in range(len(mem_np))]   # per member: memory
            ts_mp_i.append(np.stack([b[0] for b in ts_b]).astype(np.float32))
            ts_cp_i.append(np.stack([b[1] for b in ts_b]).astype(np.float32))
            mo, co = threshold_stats(tt, ts_levels)
            ts_mo_i.append(mo.astype(np.float32)); ts_co_i.append(co.astype(np.float32))
            for m in range(len(mem_np)):
                fss_m[m].update(mem_np[m], tt)
                maniso[m].append(directional_anisotropy(mem_np[m]))
            if stations_by_tile:                  # loader is not shuffled: sample i <-> ds row i
                ens_np = ens[:, :, 0].cpu().numpy() if args.model == "fm" else None
                for i in range(pp.shape[0]):
                    ts, ty, tx = ds.metadata[ds.valid_indices[n_seen + i]][:3]
                    for st, py, px in stations_by_tile.get((ty, tx), []):
                        win = (slice(max(py - 1, 0), py + 2), slice(max(px - 1, 0), px + 2))
                        rec_g = {"timestamp": ts, "station": st, "tile_row": ty, "tile_col": tx,
                                 "pred": pp[i, py, px], "pred3": pp[i][win].max(),
                                 "target": tt[i, py, px], "target3": tt[i][win].max()}
                        if ens_np is not None:
                            rec_g["ens_mean"] = ens_np[:, i, py, px].mean()
                            rec_g["ens_p_ge_u"] = float((ens_np[:, i, py, px] >= pot_u).mean())
                        gauge_rows.append(rec_g)
            n_seen += pp.shape[0]
            per = fss.update(pp, tt, per_sample=rec is not None)
            if rec is not None:
                rec.update(per, mse_i[-1], tmax_i[-1], pp, tt)
            pot_p.update(pp); pot_o.update(tt)
            aniso_i.append(directional_anisotropy(pp))
            pk_i.append(peak_ratio(pp, tt))
            for i in range(pp.shape[0]):
                s, a, l = sal(pp[i], tt[i]); S_i.append(s); A_i.append(a); L_i.append(l)

    mse = np.concatenate(mse_i); tmax = np.concatenate(tmax_i)
    thr = float(np.percentile(tmax, args.extreme_pct)); ext = tmax >= thr
    rapsd_p = (rapsd_p / nb).cpu().numpy(); rapsd_o = (rapsd_o / nb).cpu().numpy()
    lh_p = (lh_p / nb).cpu().numpy(); lh_o = (lh_o / nb).cpu().numpy()
    pk = np.concatenate(pk_i)
    spectral_dist = np.concatenate(spec_i)

    fit_p, fit_o = pot_p.fit(), pot_o.fit()
    summary = {
        "model": args.model, "tag": tag, "split": args.split,
        "n_samples": int(mse.size), "topology_mode": topo_mode,
        # --- table columns ---
        "rmse_extreme": float(np.sqrt(mse[ext].mean())),
        "rmse_overall": float(np.sqrt(mse.mean())),
        "rapsd_log_distance": float(np.mean(np.abs(np.log(rapsd_p + 1e-12)
                                                   - np.log(rapsd_o + 1e-12)))),
        "minkowski_distance": float(mink_sum / max(nb, 1)),
        **fss.result(),
        **gpd_comparison(fit_p, fit_o, args.rl_lambdas),
        # --- diagnostics the headline metrics cannot see ---
        "anisotropy_axis_over_diag": float(np.nanmean(aniso_i)),
        "peak_ratio_median": float(np.nanmedian(pk)),
        "peak_ratio_extreme_median": float(np.nanmedian(pk[ext])) if ext.any() else float("nan"),
        "SAL_median": [float(np.median(S_i)), float(np.median(A_i)), float(np.median(L_i))],
        "extreme_threshold_mmph": thr,
        "pot_threshold_mmph": pot_u,
        "note": ("minkowski_distance is the training objective for Minkowski-trained models "
                 "and is not independent evidence there; anisotropy ~1 is isotropic, >1 means "
                 "grid-aligned structure; peak_ratio is predicted/observed patch maximum."),
    }
    if rec is not None:                                   # DECISIONS §32 reporting rule
        rec.finalize(processing_days(config[_META[args.split]], rec.n), thr, args.rl_lambdas)
        summary["dayblock_point"] = rec.table(np.ones(rec.D))
        if args.bootstrap:
            summary["dayblock_interval95"] = rec.intervals(args.bootstrap)
            summary["dayblock_B"] = args.bootstrap
        if args.leave_out:
            summary["leave_out"] = {k: rec.leave_out(v) for k, v in parse_leave_out(args.leave_out).items()}
        summary["dayblock_n_days"] = int(rec.D)
    cmax, pmax, pexc = np.concatenate(cmax_i), np.concatenate(pmax_i), np.concatenate(pexc_i)
    nexc_p, nexc_o, tw = np.concatenate(nexc_p_i), np.concatenate(nexc_o_i), np.concatenate(tw_i)
    summary["conditioned"] = case_scores(tmax, cmax, pmax, pexc, nexc_p, nexc_o, pot_u)
    summary["twcrps_mean"] = float(tw.mean())
    summary["twcrps_extreme"] = float(tw[ext].mean())
    mpmax, mnexc = np.concatenate(mpmax_i, 1), np.concatenate(mnexc_i, 1)
    mmae, emae = np.concatenate(mmae_i, 1), np.concatenate(emae_i)
    fkey = f"fss_thr{float(pot_u):g}_win11"
    summary["table"] = {
        **member_case_scores(tmax, cmax, mpmax, mnexc, nexc_o, pot_u),
        "mae_member": float(mmae.mean()), "mae_ensemble_mean": float(emae.mean()),
        "anisotropy_member": float(np.mean([np.nanmean(a) for a in maniso])),
        f"{fkey}_member": float(np.mean([f.result()[fkey] for f in fss_m])),
        # pixel twCRPS summed and divided by the observed pixels >= u: a model-independent count, so the
        # score stays proper; the pixel mean (twcrps_mean) divides the same sum by every pixel instead
        "twcrps_per_obs_tail_pixel": float(tw.sum() * tt[0].size / max(nexc_o.sum(), 1.0)),
    }
    if crps_i:
        crps = np.concatenate(crps_i)
        summary["crps_mean"] = float(crps.mean())
        summary["crps_extreme"] = float(crps[ext].mean())
        summary["ensemble_size"] = args.ensemble

    if args.gauge_pixels:
        import pandas as pd
        pd.DataFrame(gauge_rows).to_csv(os.path.join(out_dir, "gauge_pixels.csv.gz"), index=False)
        summary["gauge_pixels_rows"] = len(gauge_rows)
    if args.qm:
        summary["quantile_map"] = args.qm
    if args.qm_hist:
        np.savez(args.qm_hist, pred_counts=qh_pred.counts, pred_zero=qh_pred.n_zero,
                 obs_counts=qh_obs.counts, obs_zero=qh_obs.n_zero,
                 checkpoint=str(args.checkpoint or args.fm_checkpoint), list=config[_META[args.split]])
        print(f"[eval] quantile-map histograms -> {args.qm_hist}")
    with open(os.path.join(out_dir, "extremes_summary.yaml"), "w") as f:
        yaml.safe_dump(summary, f, sort_keys=False)
    np.savez_compressed(os.path.join(out_dir, "extremes_arrays.npz"),
                        mse=mse, tmax=tmax, peak_ratio=pk,
                        S=np.array(S_i), A=np.array(A_i), L=np.array(L_i),
                        spectral_dist=spectral_dist,
                        coarse_max=cmax, pred_max=pmax, p_max_ge_u=pexc,
                        n_exc_pred=nexc_p, n_exc_obs=nexc_o, twcrps=tw,
                        pred_max_members=mpmax, n_exc_pred_members=mnexc,
                        mae_members=mmae, mae_ensemble_mean=emae,
                        rapsd_pred=rapsd_p, rapsd_target=rapsd_o,
                        rapsd_loghann_pred=lh_p, rapsd_loghann_target=lh_o,
                        gpd_pred=np.array([fit_p["xi"], fit_p["sigma"], fit_p["rate"]]),
                        gpd_obs=np.array([fit_o["xi"], fit_o["sigma"], fit_o["rate"]]),
                        pot_threshold=np.float32(pot_u),
                        gamma_hat=np.concatenate(gamma_hat), gamma_target=np.concatenate(gamma_tgt),
                        thresholds=np.asarray(u_phys, dtype=np.float32),
                        ts_levels=np.asarray(ts_levels, dtype=np.float32),
                        ts_cmean_pred=np.concatenate(ts_mp_i, 1), ts_cover_pred=np.concatenate(ts_cp_i, 1),
                        ts_cmean_obs=np.concatenate(ts_mo_i), ts_cover_obs=np.concatenate(ts_co_i))
    print(yaml.safe_dump(summary, sort_keys=False))


if __name__ == "__main__":
    main()
