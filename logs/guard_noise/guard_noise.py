"""Noise of the FM reward guard's anisotropy baseline (EXPERIMENTS G3, 2026-11-25).
Reproduces the trainer's calibration loop (src/trainers/reward_finetune.py:626) on the clean full-arm FM model:
per val batch (fixed order, bs 8), one ensemble member, anisotropy of the batch. Repeated for several noise seeds,
so the spread across seeds at a given number of batches is the noise the guard bound inherits."""
import sys, json, yaml, numpy as np, torch
sys.path.insert(0, ".")
from torch.utils.data import DataLoader
from src.models.unet import LogSpaceResidualUNet
from src.data.datasets import DeterministicSRDataset
from src.trainers.reward_finetune import _make_fm, _load_sigma, load_scaler_val
from src.evaluation.tail_metrics import directional_anisotropy, peak_ratio

cfg_path, fmb, bb, out = sys.argv[1:5]
NB, SEEDS = 100, [42, 43, 44, 45, 46, 47]
c = yaml.safe_load(open(cfg_path)); dev = "cuda"
sv = load_scaler_val(c); mx = torch.tensor(sv, device=dev, dtype=torch.float32)
backbone = LogSpaceResidualUNet(in_channels=2, out_channels=1).to(dev).eval()
backbone.load_state_dict(torch.load(bb, map_location=dev)["model_state_dict"])
sigma, src = _load_sigma(c, dev); print("sigma", src, flush=True)
fm = _make_fm(c, 3, dev); fm.load_state_dict(torch.load(fmb, map_location=dev)["model_state_dict"]); fm.eval()
d = json.load(open(c["DEM_STATS"]))
ds = DeterministicSRDataset(c["PREPROCESSED_DATA_DIR"], c["VAL_METADATA_FILE"], (float(d["dem_mean"]), float(d["dem_std"])),
                            sv, split="validation", topology_mode=c.get("TOPOLOGY_MODE", "euler"))
dl = DataLoader(ds, batch_size=int(c.get("REWARD_BATCH_SIZE", 8)), shuffle=False, num_workers=2)
dec = lambda y: torch.relu(torch.expm1(torch.clamp(y, 0.0, 1.0) * mx))
batches = [b for _, b in zip(range(NB), dl)]
res = {}
for s in SEEDS:
    torch.manual_seed(s); per_batch, per_patch, per_batch_peak = [], [], []
    with torch.no_grad():
        for X, Y, _ in batches:
            X = X.to(dev); mu = backbone(X)
            f = dec(mu[:, 0:1] + sigma * fm.sample(torch.cat([X, mu[:, 0:1]], 1), n_steps=int(c.get("FM_SAMPLE_STEPS", 16)),
                                                   method=c.get("FM_SAMPLER", "heun"), in_channels=1))
            a = f.squeeze(1).cpu().numpy()
            per_batch.append(directional_anisotropy(a)); per_patch += [directional_anisotropy(p) for p in a]
            # peak guard as the trainer: median over batches of the per-batch median peak ratio
            per_batch_peak.append(float(np.nanmedian(peak_ratio(a, dec(Y.to(dev)[:, 0:1]).squeeze(1).cpu().numpy()))))
    res[s] = {"per_batch": per_batch, "per_patch": per_patch, "per_batch_peak": per_batch_peak}
    print(s, {n: round(float(np.nanmean(per_batch[:n])), 3) for n in (8, 20, 50, 100)},
          "peak", {n: round(float(np.nanmedian(per_batch_peak[:n])), 3) for n in (20, 100)}, flush=True)
json.dump(res, open(out, "w"))
