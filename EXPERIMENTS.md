# Experiment tracker

Last updated: 2026-11-23 (fss cut, windowed-spectral bracket and MSE + QM rows in §3b: G2; FM area-only bracket aborted at both weights, FM seed-43 rows: E3)

**Read first:** `DECISIONS.md` (why things are the way they are, and what is already ruled
out), then `CLAUDE.md` (operational traps), then this file (the compute node in §0, what exists and what's next).
`MINKOWSKI_DOCS.md` documents the loss itself; `RESEARCH_NOTES.md` holds the theory
framework, the definition-of-extreme question and the regime-aware design notes.

Conventions: paths relative to repo root. Deterministic evals on the full test set
(n = 285,383). Generative evals on 4,096 patches, M = 16, heun-16 unless noted.
**All tail columns at POT u = 31 mm/h**, so rows at other levels are not comparable.
**From v4 on, the target is the 1-h accumulation (DECISIONS §21, 2026-10-08).** Every
number below is on 15-min rates and is not comparable with hourly results; u = 31 is a rate
level and is re-derived for hourly data.

**Two caveats that apply to every number below** (details in §5 and DECISIONS §15):
- **The test split is not independent of train.** Splits are random at patch level over
  the same 15 months, so every test patch has a train patch at the same timestamp and on
  the same tile within ±1 h. Test scores measure interpolation within storms the model
  was trained on, not generalisation.
- **The tail is contaminated by radar artefacts and holed by the declutter step.** Tail
  columns are measured on data that has not been screened yet.

---

## 0. Compute node

Our group is assigned **one GPU, identified by its UUID** (`GPU-9e0aab27-…`, below), not a node.
Runs go wherever that card is. It was in **node34** until the reboot of 2026-11-03 and is in
**node32** since (same two cards, same PCI slots, same CPU layout); the move may be temporary.
node34 now holds one unrelated card (`GPU-1765684b-…`). The node is **shared with other users**.
To find the card: `grep -l 9e0aab27 /proc/driver/nvidia/gpus/*/information` on each node.

**Update 2026-11-20: node32 is ours** (researcher). node32 rebooted 2026-11-19 14:09-15:20 (it killed the FM R4
queue at `ctl_cut_s42`, relaunched 2026-11-20 08:56). Since then it holds only our card, at PCI 83:00.0, which is
now **index 0**, not 1. Every launcher that hardcodes `CUDA_VISIBLE_DEVICES=1` now fails at `import src`
(`NodeLimitError`, no silent wrong pick). The maintained launchers (`launch_unet_analytical`, `launch_flow_matching`,
`launch_flow_matching_cfg`, `run_full_eval`, `eval_losses`, `launch_eval_losses`, `check_sampler`, `sweep_reward`)
and `run_fm_r4_queue.sh` now select the card by UUID or by env.sh's index; ~20 one-off scripts still say `1`.
Another user (linanxu) still ran ~10 CPU-bound processes on node32 on 2026-11-20, and the **8-core limit (cores
4-11) stays** (researcher, 2026-11-20). The GPU 0 row below describes node32 before the reboot.

| | |
|---|---|
| CPU | 12 cores: 2 × Intel Xeon E5-2620 v3 (6 cores each, no SMT). NUMA node 0 = cores 0–5, node 1 = cores 6–11 |
| GPU 0 | RTX PRO 6000 Blackwell Max-Q (97.9 GB), PCI 02:00.0, UUID `GPU-a62d786a-…`. **Not ours: never use** |
| GPU 1 | RTX PRO 6000 Blackwell Max-Q (97.9 GB), PCI 83:00.0, UUID `GPU-9e0aab27-00b0-8d7e-df63-922075bf41b4`, NUMA-local to cores 6–11. **The only GPU we use** |
| Environment | micromamba env `dl-stable` (torch 2.10.0+cu128) |

**Limits: GPU 1 only, and at most 8 cores at any time**, so that at least 4 stay free for
others.

- **CPU:** all of our jobs are pinned to **cores 4–11**. That set is GPU 1's NUMA node
  (6–11) plus 4–5, and it leaves 0–3 free on GPU 0's socket. Affinity is inherited, so
  DataLoader workers and process pools stay inside the same 8 cores. *Everything running
  at once shares them*, so size worker pools against the total. Example: fetcher (2) +
  audit (6) = 8.
- **GPU:** `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`. The two cards are
  identical, so a wrong pick would not show in any log. Only the PCI order or the UUID
  tells them apart.

**How it is enforced** (added 2026-09-23):
- `src/node_limits.py` runs on `import src`, i.e. in every training, eval and data script.
  - *CPU:* it pins the process to cores 4–11 and caps torch threads at 8.
  - *GPU:* if nothing is set, it sets GPU 1 in PCI order. It raises `NodeLimitError` for any
    other `CUDA_VISIBLE_DEVICES` (including `0`, `0,1`, or GPU 0's UUID). If CUDA is already
    initialised, it checks the visible device's UUID.
  - It is a no-op on hosts without our card. *Since 2026-11-04 it detects the node by our GPU's UUID*
    (read from `/proc/driver/nvidia/gpus`, without starting CUDA), not by hostname. The hostname check
    (`node34`) silently switched every guard off when the card moved to node32. The default index is our
    card's position in PCI order, so it follows the card. If the card lands on a node without cores
    4-11, `import src` raises instead of pinning wrongly. Tests: `tests/test_node_limits.py`.
- `scripts/hpc/env.sh` exports our card's PCI-order index (1 on node32; it previously exported
  `CUDA_VISIBLE_DEVICES=0`), and pins the launching shell to cores 4–11 when the card is on the node.
- The launchers with a `GPU` override (`run_full_eval`, `eval_losses`, `launch_eval_losses`,
  `sweep_reward`, `check_sampler`) refuse anything but `GPU=1`. `run_diagnosis.sh` used
  GPU 0 and now uses 1.
- `launch_data_quality.sh` defaults to 6 workers and refuses more than 8.
- **Verified live:** `import src` gives affinity 4–11, torch at 8 threads, one visible device
  with GPU 1's UUID (PCI bus 0x83), and DataLoader workers on 4–11. `CUDA_VISIBLE_DEVICES=0`
  raises.

**Per-job budgets that fit.** A job's DataLoader and pool sizes are set in `config.yaml`
(`NUM_WORKERS: 4`, `MAX_WORKERS: 4`) and in script flags.
- 1 training run: main + 4 workers = 5.
- The fetcher: 2 (currently on cores 4–5).
- A data-quality audit: 6.
- Do not start a second CPU-heavy job alongside a full audit plus the fetcher.

### Shared filesystem: per-file reads stalled two nodes (added 2026-11-18)

**What happened.** node32 (2026-11-05, ~19 h of FM training lost) and node40 (2026-11-16 to 11-18, the v2 parity
audits blocked for ~2 days) both froze the same way. The NFSv4 client's state manager for server1 (`/work`), kernel
thread `10.2.1.210-manager`, spun at ~100% CPU. Every uncached open on that node took 2-8 s (3 ms elsewhere),
DataLoader workers sat in `D`, and Python could not even import torch. Only root on the node could recover it.
CPU, local disk and `/home` stayed normal, which is why a load check on the node shows nothing wrong.

**We caused it** (inference from strong correlation, not a kernel trace). The patch stores keep one file per patch
per array (chunks `[1,128,128]`, ~8M files in v4_adv train). Each training sample opened and closed three files,
each with a read delegation, so a training node ran 700-1,500 NFS CLOSE + DELEGRETURN per second for days. Other
nodes ran 4-9 per second.

**Fix** (main `eb95325`, `989b3bd`, `4338fbe`):
- *Packed copy:* `scripts/data/pack_store.py` writes `<store>.packed`. It holds the chunk bytes of
  `original_precip`, `interpolated_precip` and `gamma_targets` concatenated into a few part files plus an index.
  `src.data.packed_store.open_store` serves them with `pread` on file descriptors opened once per process. Decoded
  arrays are bit-identical (tests, plus a 2,000-row check per array). Only `patches_v4_adv` is packed (41 GB).
- *Guard:* `open_store` refuses a store whose hot arrays keep one file per patch and that has no packed copy, and
  refuses a pack whose `.zarray` no longer matches the store. It warns once per array when an unpacked array
  (`coarse_precip`, `max_rate`, `n_wet`) is read through a packed store. The datasets and six analysis scripts
  read through it.
- *Check:* `ssh <node> bash scripts/hpc/nfs_rate.sh` gives the node's NFS ops/s on `/work`. Measured 2026-11-18:
  node40 with two packed audits, 0 CLOSE/s. The node32 FM run went from 1,102/s on the old path to 0/s after the
  switch, at the same 1.60 it/s.

**Rules:** read patch stores only through `open_store`. Repack after building or editing a store. Check
`nfs_rate.sh` after every launch. If a run stops progressing, look for `10.2.1.210-manager` in `top -H` on that node
first, and time an uncached open on `/work`; the remedy needs root (`echo 2 > /proc/sys/vm/drop_caches` or a remount).

---

## 1. Checkpoints

### Deterministic backbones — `runs/sr_analytical/`

| Run | Loss | Weight | Epochs (stop / best) | Status |
|---|---|---|---|---|
| `UNet_Ana_20260623_144958` | MSE only (vanilla) | 0 | 69 / 64, early stop | **reference backbone** for all FM runs |
| `UNet_Ana_20260731_100128` | MSE + Minkowski | 1e-4 | 47 / 46, interrupted | **Study-1 winner** |
| `UNet_Ana_20260630_111918` | MSE + Minkowski | 1e-4 | 100 | full-length run, not evaluated |
| `UNet_Ana_20260722_081033` | MSE only | 0 | 34 | short vanilla, not evaluated; matches the v2 competing runs on every loss value |
| `UNet_Ana_20260729_104637` | MSE + Minkowski | 1e-3 | | **discard**: reward hacking (DECISIONS §2) |
| `UNet_Ana_20260812_085343` | MSE + spectral | 1e-4 shared | | v1, inert |
| `UNet_Ana_20260817_113622` | MSE + ssim | 1e-4 shared | | v1, inert |
| `UNet_Ana_20260829_033325` | MSE + spectral | 5e-4 | 25 / 25 | v2, inert (under-weighted ~70×) |
| `UNet_Ana_20260827_151319` | MSE + opticalflow | 4e-5 | 25 / 25 | v2, inert (under-weighted ~140×) |
| `UNet_Ana_20260826_041128` | MSE + wetarea | 2e-2 | 25 / 25 | v2, active but degenerate |
| `UNet_Ana_20260824_155753` | MSE + ssim | 1.6e-4 | 25 / 25 | v2, inert, and the loss is buggy (§3) |

### Flow matching — `runs/sr_flow_matching/`

| Run | Backbone | σ_r | Status |
|---|---|---|---|
| `flow_matching_20260716_071518` | vanilla | 0.01898130588233471 | **clean reference model** |
| `Extremes_20260807_111521` | Minkowski (0731) | 0.019811755046248436 | Study-2 cell (evaluated from `fm_best.pth`) |

### Reward fine-tuning — `runs/sr_fm_minkowski/`

| Run | Mode | Row in tab:iid | Status |
|---|---|---|---|
| `Extremes_20260804_170256` | distributional | FM + Minkowski reward | first coupling. Called "null-to-negative" on 09-13; **best FM row on FSS and RL bias** after the 09-16 re-eval |
| `Energy_20260811_171310` | energy + retention (w=1.0) | FM + Minkowski energy | best exceedance ratio and RAPSD |

Both are evaluated from `fm_mink_latest.pth` (DECISIONS §10).

### v4 hourly checkpoints (`patches_v4_adv`, from 2026-10-21; added 2026-11-20)

The tables above are pre-v4 (15-min rates, mirrored DEM) and are not comparable with these. U-Net runs live in
`.claude/worktrees/radar-day-exclusion/runs/sr_analytical/` (`rtx6000-…/runs` is a symlink to the same place); FM
R4 runs in `.claude/worktrees/fm-r4/runs/`. Every R4 / G2 run evaluates `unet_latest.pth`.

| Label | Run | Status |
|---|---|---|
| vanilla v4 (MSE) | `UNet_Ana_20261021_211732` | **reference backbone, full arm** (MAE 0.04390, aniso 2.12 on val) |
| `r4_mse_full_s42_v100` / `_s43` / `_s44` | `UNet_Ana_20261105_150530` / `20261109_125359` / `20261111_162434` | R4, evaluated (§3b) |
| `r4_mse_cut_s42` / `_s43` / `_s44` | `UNet_Ana_20261105_142458` / `20261107_150924` / `20261111_143655` | R4, evaluated; **s42 is the cut-arm FM backbone** |
| `r4_mse_randdrop_s42` | `UNet_Ana_20261107_151025` | R4 size-matched control, evaluated |
| `r4_mink_full_s42` / `_s43` / `_s44` | `UNet_Ana_20261105_150601` / `20261109_125433` / `20261111_170644` | R4, Minkowski 6.0e-5, evaluated |
| `r4_mink_cut_s42` / `_s43` / `_s44` | `UNet_Ana_20261105_150429` / `20261107_150954` / `20261111_152845` | R4, evaluated |
| `r4_area_full_s42` / `r4_area_cut_s42` | `UNet_Ana_20261109_125328` / `20261109_125213` | R4 area-only, evaluated |
| `r4_wmse_full_s42` / `_cut_s42` | `UNet_Ana_20261118_151313` / `20261120_003042` | G2, wmse 4.3e-4; both evaluated (§3b); cut early-stopped at epoch 23 |
| `r4_quantile_full_s42` / `_cut_s42` | `UNet_Ana_20261118_151343` / `20261120_004843` | G2, quantile 0.068; both evaluated |
| `r4_fss_full_s42` / `_cut_s42` | `UNet_Ana_20261118_151413` / `20261120_071846` | G2, fss 2.1e-4; both evaluated (cut 25/25, done 11-21 21:40) |
| `r4_spectral_hann_full_s42` / `_cut_s42` | `UNet_Ana_20261118_151446` / `20261120_004443` | G2, windowed spectral 0.51; both evaluated (**looks like hacking in both arms**, §3b) |
| `r4_spectral_hann_{full,cut}_s42_w0.17` / `_w0.051` | `UNet_Ana_20261121_132752` / `132823` (0.17); `20261121_150629` / `224857` (0.051) | G2 bracket, 25/25 each; evaluated on val only (§3b). **0.051 is the reported pair** (DECISIONS §45; gamed at every weight) |
| dropped (G0) | SSIM full/cut, wet area full/cut, optical flow full/cut, unwindowed spectral (0.15, 0.05, 0.015) | trained and evaluated in R4, not reported |

| FM (v4) | Run | σ_r | Status |
|---|---|---|---|
| FM base, full list | `radar-day-exclusion/runs/sr_flow_matching/Extremes_20261026_092630` | 0.01266805361956358 | clean reference, full arm (`fm_r4_clean_full`) |
| FM base, cut list | `fm-r4/runs/sr_flow_matching/FMbase_cut_v4adv_20261116_111924` | 0.012145508080720901 | early stop at epoch 37 (best val_fm 0.2406, epoch 32); evaluated (`fm_r4_clean_cut`) |
| FM control, full | `radar-day-exclusion/runs/sr_fm_minkowski/FMenergyctl_v4adv_20261030_141741` | full | w_reward = 0 control |
| FM + Minkowski energy_qm, full | `radar-day-exclusion/runs/sr_fm_minkowski/FMenergyqm_v4adv_20261031_022957` | full | the FM Minkowski row |
| FM R4 full s42: spectral / wetarea / SSIM | `fm-r4/runs/sr_fm_minkowski/FMr4_{spectral,wetarea,ssim}_full_s42_*` | full | evaluated; weights 96 / 7.3 / 13; dropped from the report (G0) |
| FM R4 area-only s42, w 41 (parity), full / cut | `FMr4_area_full_s42_20261115_015111` / `FMr4_area_cut_s42_20261121_093600` | full / cut | **guard ABORT after epoch 1** (peak ratio 1.204 > 1.150 / 1.401 > 1.164); 1-epoch models, evaluated by the queue as if complete: **do not use** (E3) |
| FM R4 area-only bracket, w 14 / 4.1, full | `FMr4_area_full_s42_w14_20261121_131703` / `FMr4_area_full_s42_w4.1_20261121_160647` | full | **guard ABORT at both weights** (peak ratio 1.200 after epoch 1 / 1.217 after epoch 2); cut arm not run (bracket rule); no usable FM area-only row (E3) |
| FM R4 cut s42: control / Minkowski | `FMr4_ctl_cut_s42_20261120_090336` / `FMr4_mink_cut_s42_20261120_211914` | cut | 10 epochs, evaluated (the `ctl_cut_s42_20261119_115729` dir is a partial run killed by the node32 reboot) |
| FM R4 seeds 43/44, control and Minkowski, both arms | `FMr4_{ctl,mink}_{full,cut}_s4{3,4}_*` | | `ctl_full_s43` (`_20261121_115342`), `mink_full_s43` (`_20261122_062206`), `ctl_cut_s43` (`_20261122_184051`) done and evaluated on valext/valsub; `mink_cut_s43` done; s44: `ctl_full`/`mink_full` are **1-epoch guard aborts, invalid** (G3, 2026-11-25), `ctl_cut_s44` done, `mink_cut_s44` dropped |

### Retired and deprioritised

- **DDPM, dropped** (2026-09-23): replaced by flow matching. `runs/sr_ddpm/` (3 runs from
  April plus a debugging run) and the code (`src/models/{ddpm,diffusion}.py`,
  `src/trainers/ddpm.py`, `scripts/train/train_ddpm.py`, `scripts/hpc/launch_ddpm.sh`) are
  kept but no longer maintained, compared or reported. See DECISIONS §14.
- **Emulator-based Minkowski loss, lowest priority**: `runs/emulator/`, `runs/sr_emulator/`
  (`UNet_Emu_*`, May). Worth resuming eventually as the learned alternative to the
  analytical loss. Not in any current table.

---

## 2. tab:iid — in-distribution extremes (POT u = 31), re-evaluated 2026-09-16

Source: `eval_results/extremes/*/extremes_summary.yaml` (`scripts/hpc/run_full_eval.sh`).
Outputs from before the 09-16 re-evaluation are in `eval_results_pre_patch_20260916_102140/`.

**The two blocks are not comparable with each other.** The observed tail differs between
them: `gpd_xi_obs` is 0.176 on the full test set against 0.083 on the 4,096-patch FM subset,
with 316,652 against 5,070 observed exceedances. Compare within a block only, until the FM
models are evaluated on the full set or the deterministic ones on the same subset.

**Deterministic, full test set (n = 285,383)**

| Model | RMSE_ext | FSS@89 | RAPSD | Mink | Exc. ratio | RL bias | Anisot. | Peak ratio ext. |
|---|---|---|---|---|---|---|---|---|
| Bicubic | 3.77 | 0.000 | 4.00 | 2.85 | 0.044 | 0.782 | 30.94 | 0.052 |
| Backbone (MSE) | 3.59 | 0.040 | 3.10 | 2.12 | 0.118 | 0.643 | 1.87 | 0.201 |
| + spectral (v2) | 3.68 | 0.034 | 3.89 | 2.23 | 0.057 | 0.719 | 2.24 | 0.121 |
| + ssim (v2) | 3.68 | 0.039 | 3.83 | 2.23 | 0.059 | 0.701 | 2.14 | 0.123 |
| + wetarea (v2) | 3.72 | 0.032 | 4.59 | 2.42 | 0.036 | 0.748 | 2.57 | 0.099 |
| + opticalflow (v2) | 3.67 | 0.036 | 4.03 | 2.25 | 0.057 | 0.713 | 2.36 | 0.121 |
| + Minkowski (1e-4) | 3.70 | **0.159** | **1.31** | 0.74\* | **0.244** | **0.445** | 0.73 | **0.659** |

**Generative, 4,096-patch subset, M = 16, heun-16**

| Model | RMSE_ext | FSS@89 | RAPSD | Mink | Exc. ratio | RL bias | Anisot. | Peak ratio ext. | CRPS_ext |
|---|---|---|---|---|---|---|---|---|---|
| FM (clean) | 3.00 | 0.315 | 0.78 | 0.84 | 0.475 | 0.165 | 1.35 | 0.567 | 0.305 |
| FM + Minkowski reward | 3.00 | **0.321** | 0.65 | 0.83\* | 0.534 | **0.114** | 1.32 | 0.584 | 0.305 |
| FM + Minkowski energy | 3.01 | 0.269 | **0.55** | 0.83\* | **0.538** | 0.126 | 1.24 | 0.603 | **0.302** |
| FM on Minkowski backbone | 3.03 | 0.273 | 0.74 | 0.82\*\* | 0.466 | 0.141 | 1.27 | **0.731** | 0.308 |

FSS@89 uses window 5. \* This is the training objective, so it is not independent evidence.
\*\* The conditional mean was trained on the Minkowski loss, so this is partly circular.

GPD ξ error is a **secondary diagnostic only** (DECISIONS §10), and it is comparable only
within a block. Deterministic: bicubic 0.131 · MSE 0.029 · spectral 0.013 · ssim 0.009 ·
wetarea 0.007 · opticalflow 0.053 · Minkowski 0.099. FM: clean 0.063 · reward 0.088 ·
energy 0.067 · on Mink backbone 0.110. The energy row's "best ξ in the table" (0.043) from
09-13 no longer holds.

**What changed against the 09-13 table.** The bicubic and FM + reward rows now have their
u=31 tail columns. The FM rows moved: FM clean FSS 0.289 → 0.315, FM on Minkowski backbone
FSS 0.148 → 0.273 and RL bias 0.236 → 0.141, FM + reward FSS 0.268 → 0.321. The cause of
each shift has not been attributed yet. The 09-16 commit added the σ_r guard, and a σ_r
mismatch is the known way to break the Minkowski-backbone cell (DECISIONS §12).

**Consequence for DECISIONS §3.** Within the FM block, both Minkowski couplings now
**improve** the exceedance ratio (0.475 → 0.534 / 0.538) and the RL bias
(0.165 → 0.114 / 0.126). The reward coupling does this with no FSS cost. The "does not help
flow matching" conclusion was drawn from the 09-13 numbers, so it is **reopened** rather
than settled. It still rests on one seed and one 4,096-patch subset.

## 3. tab:prelim — baseline metrics (full test set), re-evaluated 2026-09-16

| Model | MAE | ΔMAE vs vanilla | MAE_ext | Mink | Isoperim % | RAPSD | SAL S |
|---|---|---|---|---|---|---|---|
| vanilla | 0.0499 | — | 0.4030 | 2.12 | 4.57 | 3.05 | 1.27 |
| spectral v2 | 0.0502 | +0.6% | 0.4103 | 2.23 | 4.41 | 3.87 | 1.15 |
| ssim v2 | 0.0503 | +0.7% | 0.4104 | 2.23 | 4.45 | 3.81 | 1.17 |
| wetarea v2 | 0.0503 | +0.7% | 0.4101 | 2.42 | 4.17 | 4.59 | 1.27 |
| opticalflow v2 | 0.0501 | +0.3% | 0.4086 | 2.25 | 4.39 | 4.01 | 1.12 |
| Minkowski (1e-4) | 0.0519 | +3.8% | 0.4195 | 0.74 | 3.53 | 1.30 | 0.34 |
| FM (clean) | 0.056† | — | 0.423† | 0.83‡ | 4.29‡ | 0.79‡ | 0.50‡ |

† ensemble mean, ‡ single arbitrary member. The FM row is on a 25,600-patch subset and dates
from **before** the 09-16 re-evaluation (there is no `eval_results/backbone/fm*`), so do not
compare it with the rows above.

**Activity check:** an auxiliary loss that costs < ~1% MAE against vanilla has not entered
the objective, so its structural columns say nothing. All four competing losses fail it.

**Activity audit (2026-09-23)**, from `tools/gradient_audit.py`: 512 × 128 patches, fp32,
GPU 1, noise-corrected full-gradient norms, jackknife errors. Raw output is in
`eval_results/gradient_audit/2026-09-23/`; the math is in `notes/gradient_audit.pdf` (the
appendix has these numbers). It replaces a first 6-batch estimate (`tools/gradient_audit_v0/`),
whose parity values were dominated by minibatch noise: at the converged vanilla checkpoint the
MSE gradient is 96% noise, so parity is ill-posed there.

| Loss | λ used | r at init (λ/λ*) | r at own ckpt | cos at own ckpt | own loss vs vanilla (95% CI) | verdict |
|---|---|---|---|---|---|---|
| Minkowski | 1e-4 | 0.095 | **1.22** | **−0.986** | **−64.8%** [−65.9, −63.8] | active, at equilibrium |
| wetarea | 2e-2 | 1.0 | **0.74** | **−0.967** | **−13.9%** [−15.8, −12.1] | active (drizzle band only) |
| ssim | 1.6e-4 | 1.7e-4 | 0.157 | +0.47 | +0.1% [+0.0, +0.2] | bystander |
| spectral | 5e-4 | 1.7e-3 | 0.021 | +0.92 | +2.5% [+0.9, +4.4] | bystander |
| opticalflow | 4e-5 | 3.7e-5 | 0.0066 | −0.47 | −2.6% [−6.4, +1.2] (n.s.) | inert |

- **How to read it.** A term that trained actively ends at the equilibrium of the combined
  objective: share → 1 and cos → −1 (notes §4). Minkowski and wet area sit on it. The other
  three are far off, with their gradients still aligned with the MSE.
- **The own-loss test agrees with the equilibrium test.** Spectral and SSIM are slightly
  *worse* than vanilla on their own loss. The 34-epoch vanilla model is also worse than the
  64-epoch one, so this is under-training at 25 epochs.
- **At initialisation every aux gradient is aligned with the MSE** (|cos| 0.77–0.96), so
  all terms start as bystanders. Minkowski too starts 10× below parity, and it takes over
  only as ‖∇MSE‖ collapses during training.
- **Weights in parity units at init:** Minkowski ~10⁻¹, spectral ~10⁻³, SSIM ~10⁻⁴, optical
  flow ~4·10⁻⁵, wet area 1. The first audit's "70× / 140× too little" factors came from the
  noisy vanilla checkpoint and are superseded.
- **SSIM is buggy** (`src/losses/competing.py:101-110`). The per-sample `data_range`
  collapses on dry patches, and eps=1e-6 swamps `c1·c2`. As a result `SSIM(target, target)`
  scores 0.465 and an all-zero prediction 0.499: about 93% of the loss range is an
  unreachable floor.
- **The runs are not matched.** The competing runs had 25 epochs (still improving at 25);
  Minkowski had 47 and vanilla 69. A 34-epoch vanilla run is indistinguishable from the
  spectral, SSIM and optical-flow models, so their worse tails are under-training plus an
  inert term. They are not evidence that those losses are harmful.
- **Flow matching:** the competing losses are not implemented at all
  (`reward_finetune.py:263` hard-codes the Minkowski loss).

---

## 3b. R4 cells on validation — hourly, u = 50.1 mm (evaluated 2026-11-09 / 11-12)

Source: `eval_results/{extremes,backbone}/v4adv_val/r4_*` (172,050 val patches, `unet_latest`, `gpd_xi_obs` +0.183
in every row). Figures: `figures/v4adv_val_r4_{summary,area,spectral,spectra}/`; full spectral table with RL and
peak columns in `figures/v4adv_val_r4_spectral/table.md`. Exc. ratio and hit rate are on the patches whose observed
max is >= u (`conditioned.obs_selected`). Vanilla v4 (`UNet_Ana_20261021_211732`): MAE 0.04390, anisotropy 2.12.
**This is validation, not the R4 test (F2 not run).**

| Cell | MAE | Aniso | Exc. ratio | Hit | FSS@50.1 w11 |
|---|---|---|---|---|---|
| MSE full s42 / s43 | 0.0440 / 0.0438 | 2.30 / 2.12 | 0.096 / 0.087 | 0.042 / 0.031 | 0.325 / 0.295 |
| MSE cut s42 / s43 | 0.0445 / 0.0439 | 2.32 / 1.98 | 0.072 / 0.055 | 0.022 / 0.014 | 0.276 / 0.214 |
| MSE random-drop s42 | 0.0441 | 2.07 | 0.111 | 0.040 | 0.329 |
| Minkowski full s42 / s43 | 0.0457 / 0.0466 | 0.52 / 0.57 | 0.150 / 0.150 | 0.216 / 0.327 | 0.398 / 0.332 |
| Minkowski cut s42 / s43 | 0.0466 / 0.0460 | 0.52 / 0.49 | 0.165 / 0.140 | 0.289 / 0.234 | 0.389 / 0.352 |
| Area-only full / cut s42 | 0.0449 / 0.0456 | 1.41 / 1.51 | 0.209 / 0.213 | 0.194 / 0.210 | 0.500 / 0.493 |
| SSIM full / cut s42 | 0.0444 / 0.0440 | 1.69 / 1.67 | 0.098 / 0.060 | 0.047 / 0.027 | 0.331 / 0.253 |
| Wet area cut s42 | 0.0436 | 1.68 | 0.065 | 0.024 | 0.265 |
| Spectral full s42, w 0.15 / 0.05 / 0.015 | 0.0481 / 0.0454 / 0.0443 | 2.25 / 1.92 / 1.65 | 0.318 / 0.174 / 0.051 | 0.779 / 0.561 / 0.048 | 0.312 / 0.308 / 0.198 |
| Spectral cut s42, w 0.15 | 0.0464 | 2.29 | 0.188 | 0.348 | 0.304 |
| *G2 (2026-11-20):* wmse full s42, 4.3e-4 | 0.0467 | 2.36 | 0.170 | 0.079 | 0.411 |
| quantile full s42, 0.068 | 0.0495 | 1.95 | 0.139 | 0.047 | 0.394 |
| fss full s42, 2.1e-4 | 0.0458 | 1.28 | 0.490 | 0.456 | 0.646 (own objective) |
| windowed spectral full s42, 0.51 | 0.0451 | 1.19 | 0.198 | 0.369 | 0.303 |
| *G2 cut (2026-11-21):* wmse cut s42 | 0.0491 | 2.59 | 0.055 | 0.024 | 0.239 |
| quantile cut s42 | 0.0500 | 1.79 | 0.098 | 0.033 | 0.334 |
| windowed spectral cut s42 | 0.0449 | 1.20 | 0.108 | 0.305 | 0.182 |
| *G2 (2026-11-22/23):* fss cut s42 | 0.0459 | 1.17 | 0.368 | 0.518 | 0.550 (own objective) |
| windowed spectral full s42, w 0.17 / 0.051 | 0.0446 / 0.0443 | 1.25 / 1.26 | 0.153 / 0.113 | 0.356 / 0.203 | 0.300 / 0.305 |
| windowed spectral cut s42, w 0.17 / 0.051 | 0.0445 / 0.0447 | 1.22 / 1.24 | 0.107 / 0.077 | 0.261 / 0.118 | 0.260 / 0.269 |
| MSE + QM full / cut s42 | n/a | 2.22 / 2.30 | 1.035 / 0.781 | 0.199 / 0.137 | 0.412 / 0.465 |

**Provisional reading (2026-11-16, not yet in DECISIONS §43):**
- *MSE loses tail when the extremes are cut:* exc. ratio -25 to -35% and FSS@50.1 -0.05 to -0.08 in both seeds; the
  size-matched random-drop control does not degrade, so it is the removed extremes, not the row count.
- *Minkowski shows no cut penalty:* cut and full overlap within the seed spread, the interaction H3 predicts. The
  spread is large (full hit rate 0.216 vs 0.327 across seeds), so with 2 seeds this is suggestive only; s44 pending.
- *Area-only* has the highest FSS@50.1 and exc. ratio at about half Minkowski's MAE cost, but anisotropy 1.4-1.5
  against Minkowski's 0.5: look at the panels before believing it.
- *Spectral games the tail at 0.15 and 0.05* (false alarms 9.7% / 3.9% of cases, RL bias up to +85x). Against the
  bracket rule of `run_r4_spectral_bracket_node32.sh`, 0.05 fails the false-alarm test and 0.015 misses the
  activity test by a hair (MAE 1.0098 x vanilla vs >= 1.01), so no weight passes (computed from the summaries;
  the bracket log is not in this checkout).

**G2 full rows (2026-11-20, `UNet_Ana_20261118_*`, same protocol):** false-alarm rates (max >= u predicted where
the observed max is below): MSE 0.0001, Minkowski 0.0004, wmse 0.0001, quantile 0.0001, fss 0.0039, windowed
spectral 0.0140. RL bias (mean abs): MSE 0.31, Minkowski 0.43, wmse 0.54, quantile 0.25, fss 0.30, windowed spectral
13.0. All four are active (MAE +2.7% to +12.7% vs vanilla). Windowed spectral shows the false-alarm and RL-bias
signature of the unwindowed spectral hacking; fss's FSS@50.1 is its own objective. Panels not yet looked at.

**G2 cut rows (2026-11-21, seed 42 only):** exceedance ratio full -> cut: MSE 0.096 -> 0.072 (-25%), Minkowski
0.150 -> 0.165 (+10%), wmse 0.170 -> 0.055 (-68%), quantile 0.139 -> 0.098 (-29%), windowed spectral 0.198 -> 0.108
(-45%). FSS@50.1 falls with the cut for every rival (wmse 0.411 -> 0.239). *Provisional reading:* every rival loss
pays a cut penalty at least as large as MSE's, and Minkowski does not; the H3 pattern of the 3-seed MSE/Minkowski
comparison extends to the rivals. One seed per rival, validation only (fss cut landed 11-21, below). wmse cut also has the highest
anisotropy (2.59) and RL bias (0.63). Windowed spectral keeps its hacking signature in the cut arm (false alarms
1.1%, RL bias 6.9). False alarms cut: MSE 0.0000, Minkowski 0.0014, wmse 0.0000, quantile 0.0001.

**G2 rows added 2026-11-23 (seed 42, val; ΔMAE vs vanilla 0.04390):**
- *fss cut* (`UNet_Ana_20261120_071846`, 25/25): exc. ratio 0.490 -> 0.368 (-25%), FSS@50.1 0.646 -> 0.550, false
  alarms 0.0039 -> 0.0057, RL bias 0.30 -> 0.39, ΔMAE +4.6%. fss pays a cut penalty like MSE's, so every G2 rival
  now has its cut cell and Minkowski is still the only loss without a cut penalty (one seed per rival, val only).
- *Windowed-spectral bracket {0.17, 0.051}:* no weight is clean. False alarms full / cut: 0.51 0.0140 / 0.0112,
  0.17 0.0114 / 0.0070, 0.051 0.0039 / 0.0017; RL bias (mean abs) 13.0 / 6.9, 9.6 / 3.1, 1.6 / 0.26. ΔMAE full / cut:
  +2.7 / +2.3%, +1.5 / +1.4%, +0.8 / +1.8%. 0.17 keeps the hacking signature; full@0.051 misses the activity test
  (< +1%) and still has 5x MSE's RL bias (1.58 vs 0.31); only cut@0.051 looks clean, at exc. ratio 0.077 (MSE cut 0.072). Every
  weight passes the anisotropy bound (<= 2.54), so the §16 rule alone would pick 0.51: the false-alarm and RL checks
  decide here.
- *Spike check (2026-11-23, all 1,024 `val_extremes1024` patches; `radar-day-exclusion` worktree
  `logs/edge_check_spectral.{sh,py}`, numbers `eval_results/fields/v4adv_valext_all_spectral_edge.txt`, figure
  `figures/spectral_hann_edge_check/false_alarms_w0.051_full.png`):* **every windowed weight games the loss with a
  1-2 px spike at the patch centre.** Patch max within 8 px of the centre, full / cut: 0.51 54 / 53%, 0.17 53 / 48%,
  0.051 41 / 35%; target 1.3%, MSE 1.2 / 1.4%, Minkowski 1.4 / 1.3%. 100% of the windowed runs' false alarms sit at
  the centre (median 0.7 px from it); peak / mean of 8 neighbours 10-30 (target 1.9). No edge spikes (max within 2 px
  of the edge: 1-3%, target 8.7%). The Hann window moved the unwindowed edge spikes to the centre, where it weights
  most. (The earlier "5/6 panel patches at the edge" line for unwindowed spectral does not reproduce on the saved
  6-patch bundles: 0/6 at 0.15, 3/6 at 0.05.)
- ***Decision (researcher, 2026-11-23, DECISIONS §45): windowed spectral is reported at w = 0.051, flagged as gamed;
  the paper states that the loss is gamed by spike injection at every weight.***
- *MSE + QM:* exc. ratio 1.035 / 0.781 (full / cut), hit 0.199 / 0.137, false alarms 0.0011 / 0.0005, RL bias
  0.49 / 0.06, anisotropy unchanged (2.22 / 2.30). Quantile mapping is built to match the marginal, so the
  exceedance ratio near 1 is by construction, not structural evidence; the hit rate (0.20 vs Minkowski 0.22) is the
  fairer comparison. No MAE column (`eval_backbone.py` has no `--qm`).

**Update 2026-11-16 (all 25 cells evaluated):**
- *Three seeds, mean ± sd (val):* MSE full / cut exc. ratio 0.086±0.012 / 0.059±0.012, FSS@50.1 0.297 / 0.239;
  Minkowski full / cut 0.160±0.018 / 0.157±0.015, FSS 0.373 / 0.381. The H3 pattern holds with 3 seeds (val only).
- *Optical flow is dropped from the comparison (researcher, 2026-11-16).* The code works (no fallback); the loss is
  ill-posed here. Its teacher is the coarse input, block-upsampled to 2 km, advected by a flow estimated between the
  input and the target; input and target are the same hour, so the flow is ~0 (median 0.04 px, 45% of wet pixels
  exactly 0) and the teacher is the input (MAE to input 0.08, to target 0.87, peaks 2-16% of the target's). At
  w = 0.014 it trains the U-Net toward the input blocks: block-edge jump ratio 2.37 vs 1.3 for MSE / Minkowski /
  SSIM and the target, anisotropy 10-13, no exceedances. Its FM reward row is dropped too (E3).
- *Spectral at 0.15 and 0.05 hacks with patch-edge spikes:* the patch maximum sits within 2 px of the edge in 5/6
  (0.15) and 4/6 (0.05) of the six panel patches (FFT boundary). The bracket log confirms the FLAG: no weight in
  {0.05, 0.015} passes. A w = 0.03 pair (full GPU 0, cut GPU 1, node40, started 2026-11-16 10:54, labels
  `r4_spectral_{full,cut}_s42_w0.03`) was stopped the same day: unwindowed spectral is dropped (Baselines v2, G0).
- *MSE vs vanilla:* same config (MSE only, full list, 25 epochs, fp16 AMP); vanilla lies inside the 3-seed MSE spread.
- *Scorecard* (`scripts/evaluate/r4_scorecard.py`, `figures/r4_scorecard/val{ext,sub}.{png,md}`): every
  deterministic loss and clean FM, full | cut, on the FM subsets; colour = % change of each metric's error vs MSE
  full. FM-cut cells pending (E3 step 3). Figures without optical flow: `figures/v4adv_val_r4_{losses_full,losses_cut,
  spectral_bracket,spectral_cut}/`, panels `figures/v4adv_valext_fields_r4_{full,cut}/`.

## 4. Tooling

| Script | Purpose |
|---|---|
| `scripts/hpc/launch_unet_analytical.sh` | train a backbone: `<params> <w_geom> <data_pct> [<config>]` |
| `scripts/evaluate/eval_extremes.py` | tail protocol → tab:iid row |
| `scripts/evaluate/eval_backbone.py` | baseline metrics → tab:prelim row |
| `scripts/evaluate/eval_fm.py` | FM baseline metrics |
| `scripts/hpc/eval_losses.sh` | batch-evaluate all backbones, with activity check + POT guard |
| `scripts/hpc/run_full_eval.sh` | the full 09-16 re-evaluation (every row of tab:iid / tab:prelim) |
| `scripts/evaluate/make_plots.py` | all comparison figures from eval outputs |
| `scripts/evaluate/diagnose_coupling.py` | is the reward wired correctly? (minutes, one batch) |
| `scripts/hpc/sweep_reward.sh` | one-factor-at-a-time reward sweep |
| `scripts/hpc/check_sampler.sh` | sampler-fidelity check |
| `src/sweep_util.py` | `patch` a config / `collect` a summary into CSV |
| `scripts/data/fetch_opera_archive.py` | fetch OPERA RATE + QIND from the open archive onto the patch grid |
| `scripts/hpc/launch_data_quality.sh` | the whole data-quality audit below, under `setsid` |
| `scripts/data/pack_store.py` | write and check `<store>.packed`, the read path `open_store` requires (§0) |
| `scripts/hpc/nfs_rate.sh` | NFS ops/s on `/work` for one node; a healthy run shows ~0 CLOSE/s (§0) |
| `scripts/data_quality/` | raw-archive audit: clutter climatology, per-tile artefact features, split leakage, summary with candidate rules, image gallery + label sheet (see its README) |

Figures: perception–distortion plane, RAPSD with ratio panel, GPD return levels + exceedance
counts, tail/safety dot chart, SAL plane, **γ curves**, **γ residual by threshold**,
isoperimetric scatter.

---

## 5. TODO

### Highest value
- [ ] **Current plan (2026-11-04): the extreme-evaluation todo list,** section "Extreme evaluation: the
      robustness ladder" below (DECISIONS §43). It supersedes the o.o.d. items scattered in this file.
- [x] **Switch to hourly targets and finish the screen before Phase 3 (decided 2026-10-08).**
      The target is the 1-h accumulation (DECISIONS §21). A rule is kept only if it raises
      agreement with independent data (DECISIONS §22). The rule-by-rule review, the MLCast /
      EURADCLIM comparison and the hourly references are in RESEARCH_NOTES §7.4e. This is
      the last pass on the screen, so everything below is calibrated before Phase 3, and
      every threshold that can stay a split-time decision does. In order:
      *Progress 2026-10-08:*
      - Decided: the ACRR hour convention.
      - The rule set is defined in DECISIONS §23 and implemented:
        - `src/data/hourly.py`;
        - `cleaning.anchored_lines` and `clean_frame(hot_fallback=)`;
        - `radar_screen.frame_flagged_temporal`, `repeat_context` and `decide_hourly`;
        - the `hourly:` block in `configs/quality_v4.yaml`.
      - Tests: `tests/test_hourly.py`, 9 tests, all pass. The 6 failures elsewhere in the suite
        fail on HEAD too.
      - The other references (RADKLIM, COMEPHORE, lightning, IMERG, EURADCLIM) are banked for a
        later stage. Validation uses the DE/CH gauges only.
      - Launched 2026-10-08 ~14:10, detached:
        - hourly Phase 0 on the 199 days (`scripts/dataset_v2/scan_hours.py` ->
          `quality_v4/calib/hourly/`, `logs/phase0_hourly.log`);
        - the per-rule gauge ablation on the 63 gauge days
          (`scripts/data_quality/gauge_hourly.py` -> `calib/gauge_hourly/`,
          `logs/gauge_hourly.log`). Summarise with
          `gauge_hourly.py summary --out .../calib/gauge_hourly`.
      - Review page for items 1a/1b: `scripts/data_quality/review_server.py` on node34, port
        8765, reached through an ssh tunnel. It writes straight into `review.csv` / `index.csv`,
        keeping backups and Claude's calls in `index_provisional.csv`.
        - The claude.ai copy (https://claude.ai/artifact/8nXWJKv1M2ffWTQwmRbVRN, synced with
          `sync_review.py`) is not reachable from the cluster.
      - Before/after filtering: `scripts/data_quality/hourly_effect.py` (distributions, per-rule
        share lowered by intensity, hourly series). It is chained after the scan
        (`logs/chain_hourly_effect.sh` -> `calib/hourly_effect/`, `logs/hourly_effect.log`).
      - Next:
        - per-signal galleries from `calib/hourly/signals/`, including n_peak / n_wet;
        - set the provisional thresholds of §23 from the galleries and the ablation;
        - ~~an hourly `make_splits` / `build_store`~~ **done 2026-10-13** (`2c6b5f5`):
          `scripts/dataset_v2/make_splits_hourly.py` (rejection per reason x intensity bin,
          `--day_excl` for rule 5) and `build_store_hourly.py` (plain-sum target, `adv_precip`
          alongside; coarse-grid motion and tile-only advection, ~2 min per processing day on 3
          workers). Test build on 2021-07-14/15 + 1 NIMBUS day verified; 6/150 rows differed
          from metadata made before the burst rule, as expected.
      *Progress 2026-10-09 .. 10-13:* burst rule adopted (DECISIONS §26); Mahalanobis mask not
      adopted (§25, §26); radar ownership from contributing radars, radar pass rerun done
      2026-10-09 23:28 (§27); rule 5 thresholds pre-stated and applied (§28): 3,029 radar-days,
      mostly chronic isolated pixels on coastal radars, not used downstream yet. Running
      2026-10-13: the RADKLIM test of rule 3 (`iso31_radklim.py`) and the pre-build gate
      (`gate_prebuild.py`, DECISIONS §29). Limitations for the paper: `notes/opera_hourly_screen.md`
      §6. The review server (port 8765) was stopped 2026-10-13.
      1. ~~Researcher reviews~~ **Dropped 2026-10-08 (DECISIONS §24): no dataset decision
         rests on the researcher's eye.** The 144 gallery verdicts (done 2026-10-08, 100/144
         agree with Claude's) and `review.csv` (0/100) are kept only as a record. To do
         instead:
         - automatic radar-day / radar-year exclusion from a pre-stated score; *applied
           2026-10-13 (§28), RADKLIM test of the `iso31` signal running*;
         - `min_wet_jump` from the normal-operation distribution;
         - the §20 criterion 2 replaced by gauge false-alarm and miss rates; *numbers fixed
           2026-10-13 in §29 (u = 20 mm provisional), pre-build gate running*.
      2. **Decisions** (proposals in RESEARCH_NOTES §7.4e):
         - (a) hour convention: frames H-45..H, as OPERA `ACRR`;
         - (b) completeness: 4/4 frames, or fill one frame by motion interpolation;
         - (c) plain or advection-corrected accumulation;
         - (d) hot-pixel fallback: leave the pixel and code it, never 0 (breaks the exact v3
           reproduction);
         - (e) multi-frame ray test replacing the per-frame one;
         - (f) repair instead of reject for ceiling and repeated-value pixels inside rain;
         - (g) radar-disk flag only when the frame breaks from both t +- 15;
         - (h) accumulation-screen signals P1-P5, and the repair applied per frame before
           summing.
      3. **Validation harness first.** Turn `scripts/data_quality/gauge_agg.py` (copied
         2026-10-08) into a module that reports, per rule:
         - the marginal gain in log-correlation on a fixed pair set;
         - day-block bootstrap intervals;
         - the false-alarm and miss strata separately;
         - the agreement of rejected pairs.
         Fix the 1-h gauge window to the ACRR convention, then re-check the alignment.
         Baseline already measured (fixed pairs): 1 h +0.108 [0.064, 0.145].
      4. **Add RADKLIM RW (DE) and COMEPHORE (FR)** as hourly references for the
         false-negative test.
         - RADKLIM RW, DOI 10.5676/DWD/RADKLIM_RW_V2017.002, opendata.dwd.de; the 2021
           NetCDF is faulty, use the `supplement` folder.
         - COMEPHORE: data.gouv.fr; the grid changes from Aug 2024.
         Fetch only the 199 calibration days and the 63 gauge days.
         Later:
         - MTG lightning, for the NIMBUS period;
         - IMERG presence over the sea and the Balkans;
         - EURADCLIM v3.0 (DOI 10.21944/7ypj-wn68) as the comparison of cleaning methods.
         Mind the quota.
      5. **Motion fields.**
         - Install pysteps in `dl-stable` (ask first).
         - Lucas-Kanade on log rates per frame pair, on a coarse grid if needed. Time it on
           one day to cost Phase 3.
         - Test advection-corrected vs plain hourly sums on the 63 gauge days: the §22 gain,
           plus the Euler characteristic of event hours.
      6. **Implement the changes from step 2,** plus the sparse pixel-day signal store (P1-P5,
           multi-frame rays, flagged components with scores).
      7. **Re-run Phase 0** on the 199 days.
         - Per-rule galleries (strongest + random).
         - Marginal gains against the gauges, RADKLIM and COMEPHORE.
         - Flag rate against intensity and against local motion speed.
         - Explicit check of the stationary cores: Alex, Maggia/Valais, Boris, Münster,
           Valencia.
         - Decide thresholds, and freeze them in `configs/quality_v4.yaml`.
      8. **Phase 3** tile scan with per-frame codes and pixel-day signals. **Phase 4** hourly
         store, with the max 15-min rate and the wet-frame count per tile-hour, and hourly
         coarse inputs. Then a **raw-sum regression** against OPERA `ACRR` on sample hours.
      9. **Re-derive the tail on hourly data before any evaluation.** This covers POT u, FSS
         levels, `extremes_*` subsets, the §20 gate thresholds and the event tags
         (rate / accumulation). u = 31 applies to 15-min rates only.
      10. **Phase 5 gate** (DECISIONS §20) on hourly data, then retraining.
          *Done 2026-10-19 (DECISIONS §32):* v4 built (`OPERA/patches_v4`: train 1,321,889 /
          val 173,460 / test 218,513 / nimbus 381,736 tile-hours; `adv_precip` still filling,
          `logs/build_v4.log`). Gate: 1 pass, 2a fail (minor, reported as a limitation), 2b pass,
          3 replaced and passing, 4 pass, 5 explained (sub-asymptotic). **Decision: train on v4.**
          Hourly levels: u = 50.1 mm for POT fits; 20.2 / 31.7 / 50.1 mm as the hourly
          equivalents of 31 / 53 / 89 mm/h. Before the first v4 training run:
          *Status 2026-10-21 (target = advection-corrected field, `patches_v4_adv`, `configs/config_v4_adv.yaml`,
          DECISIONS §35):* store, gamma targets, dataset checks, training validator and 1-epoch smoke run
          all pass (`logs/prep_train_v4_adv.log`; two bugs in `check_datasets.py` fixed; the overfit check
          needs 600 steps on real hourly data). Radar exclusions applied (§36b/c and rsjas 2023, list
          `quality_v4/biased_radar_years_all.csv`, incl. rsjas and hrulj 2023): final lists train 1,299,686 / val 172,050 /
          test 212,803 / nimbus 378,567. **Vanilla baseline running** since 2026-10-21 ~21:20
          (`logs/exclude_then_vanilla_hrulj.log`, w = 0, 25 epochs, ~42 min each).
          - [x] hourly `PHYSICAL_THRESHOLDS` for the loss and FSS levels: the gamma step wrote them to the
                `patches_v4_adv` store (validated 2026-10-21);
          - [ ] **structural-loss weight on hourly data (DECISIONS §37).** Step 1a done: w_init = 8.5e-5
                (1e-4 transfers within 15% at initialisation). Step 1b at the trained vanilla
                checkpoint (Adam share; `tools/gradient_audit.py --run vanilla_v4=<run>`). Step 2:
                the calibrated bracket with the §16 selection rule (best exceedance ratio with
                ΔMAE <= +5% and anisotropy <= 1.2x vanilla; 3 seeds at the chosen point);
          - [ ] *(Deferred by the researcher, 2026-11-02; all v4 rows share u = 50.1 mm meanwhile.)*
                re-derive the POT level on `patches_v4_adv` (`pot_threshold.py`) before any evaluation:
                the corrected field lowers tile maxima by a median ~30% (§35);
          - [x] radar exclusions: §36b (3 radar-years), §36c (Lithuania 2026), rsjas and hrulj 2023 (researcher);
          - [ ] rule 5 is blind to a radar that is bad for weeks: its reference is the radar's own
                seasonal q99 (DECISIONS §36, rsjas). Consider a reference that excludes the radar's own
                record (neighbours only, or the radar's other years) in a future screening revision;
          - [x] `eval_extremes.py`: `--pot_threshold 50.1` on v4, plus the day-block intervals and
                leave-period-out variants (done 2026-10-19);
          - [x] hourly `PHYSICAL_THRESHOLDS` and `configs/config_v4.yaml` (DECISIONS §33);
          - [x] persistence thresholds, gamma targets, dataset checks, smoke run: done 2026-10-21 on the
                corrected store (`scripts/hpc/prep_train_v4_adv.sh`, resumed by `prep_train_v4_adv_from8.sh`);
          - [x] ownerless tile-hours excluded via `*_owned.txt` lists (DECISIONS §34);
          - [ ] **pre-break ablation (DECISIONS §34):** vanilla backbone on post-2015-12-12 train rows
                only vs on all rows, same budget and seed, both evaluated on post-break test rows
                (`full_<split>_flags.csv.gz` has `pre_break`). Pre-break fields are 1.3-6.5x more
                fragmented at 0.1 mm, where most of the Minkowski gradient sits; this decides whether
                24% of train stays. *2026-10-21:* the running vanilla baseline is the all-data arm (both
                arms select on the full val list, DECISIONS §34 amendment); the post-break arm runs after
                it on GPU 1 (`<list>_postbreak.txt` lists ready);
          - [ ] recompute sigma_r (`compute_residual_stats.py`) for each new backbone *used under an FM model*
                (not needed for the U-Net quantile_mass bracket: no FM on it, researcher 2026-11-02);
          - [x] a v4 config (store path, scaler, DEM stats) and a smoke run (`configs/config_v4_adv.yaml`,
                2026-10-21).
      Small items:
      - Fix slide 10 of `notes/mch_slides.pdf` (a front, not a ray).
      - Lagrangian version of the decorrelation table (DECISIONS §21 caveat).
      - ACRR identity checked 2026-10-08 on one ODYSSEY and one NIMBUS hour (DECISIONS §21:
        plain sum, no filtering, 4/4 frames per pixel, undetect handled differently per
        generation). Still to see: an hour with a whole frame missing from the archive.
      *Done: v4 corrected hourly store built and validated, readiness gate passed (DECISIONS §29, §32), training started 2026-10-21. The open sub-items below stay open.*
- [x] **The DEM channel of every patch is from the wrong place (bug, found 2026-09-28).** The
      DEM GeoTIFF is north-first (row 0 = north) and the precipitation stores are
      south-first (row 0 = south; checked against radar-site geography, IoU 0.878 vs 0.554
      flipped). `src/data/preprocessing.py` slices both with the same `(y_start, x_start)`, so
      each patch gets the DEM of the N-S-mirrored place: 20/20 test patches match the
      mirrored slice and 0/20 the true one, e.g. correlation −0.32 on test patch 0 (southern
      Finland). **Every trained model has had a geographically wrong DEM input.** Relative
      comparisons stand (all rows share it), but nothing about orography can be claimed, and
      absolute numbers will move once it is fixed. `dem_stats.json` was computed on the
      mirrored patches too.
      **Code fixed 2026-09-28:** `src/data/preprocessing.py::process_batch` now takes the DEM
      from `src.data.geo.load_dem_on_radar_grid`, loaded once per worker. Checked on 5 test
      patches: DEM = true ground in 5/5, precipitation bit-identical to the old store.
      Regression test: `tests/test_geo.py`.
      **Existing store regenerated 2026-09-28**, without a rebuild. Only the DEM was wrong:
      the fixed preprocessing yields bit-identical precipitation, and the gamma targets depend
      on precipitation only.
      - *DEM lookup instead of storage.* The store held just 79 distinct DEM tiles repeated
        2.85M times (89 GB). `DeterministicSRDataset` and `DiffusionSRDataset` now look the
        DEM up under each patch's `(y, x)` from the oriented full DEM (`src.data.geo.
        dem_patch`, new kwarg `dem_path`). The per-patch `<split>/dem` arrays were deleted,
        freeing ~89 GB. An in-place rewrite would have *grown* the store by +34.7 GB, since
        the true terrain compresses worse. Preprocessing no longer writes `dem`.
      - *Checks before deleting:*
        - precipitation, target and gamma identical to the old dataset code in 40/40 patches
          per class and split;
        - DEM channel = true ground in every sampled patch, RAM mode included.
      - *`dem_stats.json` recomputed exactly* from tile counts: mean 286.16, std 393.53
        (was 188.31 / 351.65, backed up as `dem_stats_mirrored_pre20260928.json`). The same
        method on the mirrored DEM reproduces the old file to 6 decimals.
      - *Consequences:*
        - every existing checkpoint was trained with the mirrored DEM and the old stats, so
          retrain before comparing anything;
        - `residual_stats*.json` (σ_r) are backbone-specific and must be recomputed after
          retraining;
        - `Mink-DDPM` (inactive since April) reads the deleted `dem` arrays and now fails
          with a KeyError. This was accepted.
      - *Not changed:* the declutter zeroing above 150 mm/h, the patch-level splits (they
        still leak, §5 above), the stale `patches/dem/dem_patch_*.npy` cache (unused), and
        `cosine_warmup_weight` vs its failing test (pre-existing).
      *Fixed 2026-09-28 (DEM looked up by (y, x)); checked on the v4 store (Mont Blanc / Dutch pixels, 2026-10-21).*
- [x] **Data quality first** (roadmap M1). Every tail number below depends on it. Policy:
      reject clear errors only, keep imperfections, no labelled set (DECISIONS §17).
      Background and agency practice: RESEARCH_NOTES §7.
      *Done for v4: the screen (DECISIONS §19-§31), radar exclusions (§34, §36), validation against gauges and RADKLIM (§29, §32).*
- [ ] **Tail-sample selection.** Score a large patch pool by patch max, and draw the
      *structural* loss batches from the top few %. This targets the pixel-mass bottleneck
      directly (DECISIONS §5, §13). Keep the MSE / velocity loss on uniform batches.
      Draw only from the *screened* pool, because ranking on max draws artefacts first.
- [x] **Gradient-norm λ rule** for all auxiliary weights (DECISIONS §9). The parity values
      are now measured (§3 activity audit).
      *Done 2026-09-23 for the 15-min weights (Adam-share matched, `DEFAULT_STRUCTURAL_WEIGHTS`); on hourly data: DECISIONS §37.*
- [ ] **Competing losses: a fair trial** (roadmap M4). Fix SSIM, calibrate λ, match epochs,
      and use 3 seeds.
- [ ] **Plot units on hourly data (added 2026-10-29).** `src/evaluation/plotting.py` labels every
      intensity axis, colourbar and field-panel title "mm h⁻¹" (lines 269, 408, 451, 533, 586-588,
      and the field titles). From v4 the target is the 1-h accumulation, so these should read "mm".
      The 15-min figures are correctly in mm h⁻¹, so take the unit from the config/product rather
      than replacing the string. Re-render `figures/v4adv_*` afterwards.
- [ ] **FM reward coupling: attribute the §38 gains and fix the coupling (added 2026-10-29).**
      Read of `src/trainers/reward_finetune.py` after the hourly fine-tunes:
      - [x] *Gradient norm per term, one batch (minutes).* Print ‖∇θ‖ of w_reward·R, w_prox·L_prox
            and w_retain·L_FM separately, for both fine-tune configs. By value the retention term is
            ~1,000x the reward term in the energy run (0.24 vs 2e-4), and train_fm falls 0.2431 -> 0.2395
            during the fine-tune, so the energy run may be mostly extra FM training.
            *Done 2026-10-29 (`scripts/evaluate/grad_norm_terms.py`, `logs/grad_norm_terms_v4adv.txt`,
            4 train batches at the clean FM checkpoint):* energy: the reward is **0.13%** of the total
            gradient norm (8.3e-4 vs 0.65 for L_FM), cos(reward, total) -0.01, so the energy fine-tune is
            continued FM training. dist: the reward is 99% of the gradient (total norm 8.3e-4, far
            below the clip at 1.0; AdamW rescales it to full lr-size steps). The anchor gradient is ~1e-4
            at the start in both, as expected for a model equal to its reference.
      - [ ] *Control fine-tune with w_reward = 0* (same config, seed and budget as the energy run),
            evaluated like the others. Any gain of FM + energy not above this control is not the reward's.
      - [ ] *Fix the proximal anchor: it is evaluated where the sampler never goes.* `x1 =
            clamp(field / max_val, 0, 1)` (lines 348-353) is a physical field scaled by 6.42 and
            saturating at 6.4 mm, while the model's coordinates are the scaled log-residual r/sigma_r
            (mostly near 0, outliers to |34|). The anchor therefore constrains the velocity at states off
            the model's paths. In the dist run (w_retain = 0) it is the only term keeping the model near
            the clean one.
      - [ ] *Make the reward reach high-intensity pixels, keeping K = 1.* The soft mask has width
            tau = 0.005u at anneal 0.05, so a pixel gets gradient only from thresholds within a few
            percent of its own value: the per-threshold gradient scales with pixel mass, and a threshold
            the prediction never reaches (the under-prediction case) contributes nothing. Design to be
            chosen; check with `tools/gradient_audit.py` (share per threshold) and `diagnose_coupling.py`.
            *Implemented and checked 2026-10-29 (DECISIONS §39):* `REWARD_FORM: quantile_mass` (quantile area +
            inverse-mass weights on perimeter/Euler), configs `config_v4_adv_fm_{dist,energy}_qm.yaml`, tests
            `tests/test_reward_form.py`, share check `scripts/evaluate/reward_threshold_share.py` (>= 20 mm:
            3.7% -> 40.9% of the gradient on the heavy subset). Still open: a fine-tune with it, after the anchor
            fix and the control above. For the energy config, rebalance w_reward vs w_retain first: with the new
            form its reward is still 0.07% of the gradient (`logs/grad_norm_terms_v4adv.txt`).
      - [x] *Where the base loss looks; tail signal vs noise (2026-10-30, DECISIONS §40).* FM loss: pixels >= 20 mm carry
            ~1% of the gradient (0.72% heavy, 0.10% random) and pull against the net direction. Reward features: the tail
            deficit is 1-3 member spreads in every channel, so noise is not the limit; 55-73% of members never reach
            20-50 mm, so reach is. FM + energy evaluated (§38): no tail gain, continued FM training.
      - [x] *Notes rewritten (2026-10-30):* `notes/minkowski_reward_coupling.pdf` now covers every loss (MSE,
            deterministic Minkowski, FM, dist, energy, anchor, retention), the gradient budget, the quantile fix,
            §40 and the general hypothesis.
- [ ] **Priority order for the corrected runs (researcher, 2026-10-30).** Each step: startup lines checked
      (form, weights, `FM_RESIDUAL_SCALE` source, GPU), `fm_mink_latest.pth` evaluated on `val_subset4096` and
      `val_extremes1024`, compared with both clean-FM draws, images looked at.
      1. [ ] **FM + Minkowski reward, distributional, `quantile_mass`.**
             - [x] Fix the proximal anchor (item above), with a test that it is zero at initialisation and
                   evaluated on the scaled residual the sampler visits. *Done 2026-10-30 (DECISIONS §41).*
             - [x] ~~Coupling check again with the fixed anchor~~: `diagnose_coupling.py` runs reward-only steps
                   and never uses the anchor, so §39's result stands. Gradient budget re-measured instead
                   (`logs/grad_norm_terms_v4adv_anchorfix.txt`).
             - [x] Fine-tune `configs/config_v4_adv_fm_dist_qm.yaml`, evaluate, compare with FM + dist (threshold).
                   *Done 2026-10-31 (DECISIONS §42): no gain over clean FM, worse than threshold dist on every
                   tail column.*
             - [x] *Done 2026-11-05 (DECISIONS §42): `FMdistqmret_v4adv_20261105_163457`, exc. 0.27 -> 0.47 on valext,
                   no top-rank overshoot; energy_qm stays the FM model, dist_qm_ret kept in reserve.*
                   **Re-run dist_qm with a retention term (researcher, 2026-11-02, DECISIONS §42)** so the two
                   reward modes share the loss settings: w_retain 1 and w_reward by the same gradient-norm parity
                   rule as energy_qm (measure with `grad_norm_terms.py` first; expect ~1). M and the spread term
                   stay as in dist_qm unless decided otherwise. Evaluate on both subsets, field panels.
                   *Config `configs/config_v4_adv_fm_dist_qm_ret.yaml` (w_reward 1.0: parity 1e-3 x 0.649 / 4.99e-4
                   = 1.30 from the §41 budget, rounded as for energy_qm). Queued after the U-Net bracket and its
                   evals: `scripts/hpc/run_qm_bracket_evals_then_distret.sh`, `logs/qm_bracket_evals_then_distret.log`
                   (gradient budget re-measured first, `logs/grad_norm_terms_v4adv_dist_qm_ret.txt`).*
      2. [ ] **FM + Minkowski reward, energy, `quantile_mass`.**
             - [x] Rebalance w_reward vs w_retain by the gradient-norm rule: REWARD_WEIGHT 1.0 (parity 1.29;
                   reward ~44% of the norm). *Done 2026-10-30 (DECISIONS §41).*
             - [x] w_reward = 0 control (`config_v4_adv_fm_energy_ctl.yaml`): attributes both energy runs.
                   *Done 2026-10-30 (§42): no tail gain, so the §38 energy row was continued FM training.*
             - [x] Fine-tune `configs/config_v4_adv_fm_energy_qm.yaml` with the new weights, evaluate.
                   *Done 2026-10-31 (§42): exceedance ratio 0.28 -> 0.67, RL bias 0.37 -> 0.09, RAPSD 1.14 -> 0.41 on
                   val_extremes1024, RMSE +0.6%; panels clean (`figures/v4adv_valext_fields_qm/`). Single seed.*
             - [ ] Seeds for energy_qm (3, as the §16 rule) before any claim. *Lower priority (researcher,
                   2026-11-02): after the other losses (dist_qm_ret, competing losses) have their rows.*
      3. [ ] **U-Net + Minkowski, `quantile_mass`.** *Port done 2026-10-30 (`MINKOWSKI_FORM: quantile_mass`,
             `QuantileMassMinkowskiLoss`, 6 tests; `configs/config_v4_adv_qm.yaml`); parity audit at init running
             (`eval_results/gradient_audit/2026-10-30_v4adv_qm_init/`). Each run is evaluated as it finishes with
             the §37 protocol (labels `mink_qm_<w>` in `eval_results/{backbone,extremes}/v4adv_val/`), started
             2026-11-02 09:11. Bracket running (`logs/bracket_qm_v4adv.log`):
             w*_qm = 7.7e-4; w = 2.6e-4 (`UNet_Ana_20261031_145244`) and 7.7e-4 (`UNet_Ana_20261101_111234`) done,
             not evaluated; 2.3e-3 started 2026-11-02 07:32, 7.7e-3 after (~20 h each).*
             Port the form to the deterministic loss
             (`src/losses/minkowski.py`; needs the target field in the loss call), tests (synthetic case with a
             known answer; unit weights reproduce the current loss), gradient share by intensity, then a new
             weight bracket (§37 weights do not carry over). Supersedes the open Study-1 weight choice.
- [ ] **Follow-ups from the researcher's margin notes on the coupling notes (2026-10-30).** Answers are folded into
      `notes/minkowski_reward_coupling.tex` (source only; the committed PDF predates them, regenerate when wanted).
      - [ ] *Spread decomposition (BANKED 2026-11-02 by the researcher; plan drafted, not run).* Measure whether the dist
            reward's pooled spread is dominated by between-patch variance: per feature, E_b[Var_m] vs Var_b(E_m) on the
            batches the reward sees. Why it matters: if between dominates, the spread term constrains patch-to-patch
            diversity, not ensemble spread, and per-condition spread cannot be targeted from one observation -> argues
            for the energy reward over the spread term.
            Draft plan: new `scripts/evaluate/spread_decomposition.py`; clean FM; 64 random *training* batches of B=8;
            both reward forms (threshold, quantile_mass); M=4 (what training sees; within biased by (M-1)/M) and M=16
            (reference), raw and bias-corrected; repeat on `val_extremes1024`; report target pooled spread as a
            reference (purely between). Check: within + between = total to 1e-6. Rule: "dominates" if corrected
            between-fraction >= 0.8 at most thresholds of every channel. Minutes on GPU 1.
            Open choices to settle on return: (1) clean FM vs the FM+dist fine-tune; (2) batch composition -- the
            answer depends on B and on how alike the batch's patches are, not only on the model; (3) add M=32 to check
            M=16 converged; (4) decision rule -- weight thresholds by their share of the reward gradient, or compare
            with the target's spread; (5) also test whether it matters: drop the spread term or use a within-patch
            spread, and measure the cosine of the reward gradient with the full one.
      - [ ] *Bulk check on dist_qm.* No retention term: compare CRPS, MAE, RAPSD and low-threshold FSS with clean FM
            before claiming the quantile form "tackles both bulk and extremes".
      - [ ] *lambda_s = 0.5 is an untested default* (inherited from `Extremes_20260804_170256`). If the spread term is
            kept, write it in convex form and choose lambda by a rule fixed beforehand.
      - [ ] *Energy score, L1 vs L2 (researcher, 2026-11-02: to be done eventually).* The current reward uses the
            L1 norm, which makes it a weighted sum of 45 CRPS, one per feature: proper, but it sees only each feature's
            marginal distribution, never how features vary together across members (e.g. whether the members with
            a large 20 mm area are the ones with a large 50 mm area). The Euclidean (L2) energy score with
            beta in (0, 2) is strictly proper for the joint law (Gneiting & Raftery 2007, from search results; the
            paper itself not yet opened). What to expect, from the literature found on 2026-11-02 (search
            snippets and abstracts, full texts not read):
            - the energy score detects mean errors well and variance / dependence errors weakly (Pinson & Tastu
              2013, DTU tech. rep.; a Gaussian upper bound on its sensitivity to dependence), so L2's theoretical
              gain may be small in practice; follow-ups dispute how strong this is (arXiv 2101.12693; Bernard &
              Mueller, arXiv 2004.11770);
            - its discrimination improves with smaller beta (Stock, PhD thesis, Siegen), which also needs fewer
              moments and so suits heavy tails;
            - the variogram score (Scheuerer & Hamill 2015, MWR 143) targets dependence directly but is not strictly
              proper and is blind to a bias shared by all components, so it complements rather than replaces.
            Our inference: under L2 the per-feature gradient is (x - y)/||x - y||, so features with large spread
            dominate and the quantile_mass weights lose their direct per-threshold control unless the features are
            standardised first. Expected outcome: similar marginal tail columns, possibly worse at the highest
            thresholds; any gain would show in joint consistency across thresholds, which no current metric
            measures. Design before running: standardisation of the 45 features, beta (1 and a smaller value), a
            joint-consistency diagnostic, and the same gradient-norm parity rule.
      - [ ] *Threshold grid as a hyperparameter (BANKED 2026-11-02 by the researcher for a later stage; order agreed).*
            Any tuning needs a rule fixed in advance, never the reported tail metrics. How the qm form weights
            intensity (Claude, from the code): (1) the trapezoid in log u gives each decade equal weight, so the
            range sets the weight and the spacing only the resolution (0.1 mm 4.9%, interior ~7%, 79 mm 3.4%,
            >= 20.2 mm 20% in all); (2) area weight 1 where populated, perimeter/Euler (n_j+1)^-alpha, alpha = 1
            flattening the per-threshold gradient (§39); (3) log1p compresses errors below ~1 mm (factor 2 at
            0.1 mm -> 0.095, at 50 mm -> 0.68); (4) the area rank reading pins only the pixel at rank n_j, so the
            top n_j* - 1 pixels above the highest populated threshold are free (gap up to the grid ratio, ~1.58x).
            Equal target-pixel spacing is rejected (97% of pixels < 1 mm would take almost every threshold);
            log-uniform spacing is kept fixed and not tuned. Check run 2026-11-02 on stored evals: energy_qm's
            peak overshoot is largest on moderate patches (valext peak ratio q90 1.73 at target max 20-50 mm,
            1.54 at 50-79, 1.30 at >= 79; clean FM 1.05 / 1.00 / 0.92), so "nothing constrains above 79 mm" is
            ruled out; the general gap hypothesis is untested. Planned order:
            - E0 (no training, ~1 h): per-threshold, per-channel gradient share binned by target intensity for the
              current qm form, heavy and random subsets (extends the §39 share script);
            - E1: add rank 1 (patch maximum) as an area reading, or extend the grid to 125 / 200 mm; prediction if
              the gap drives the overshoot: q90 peak ratio on 20-50 mm patches 1.7 -> ~1, some exceedance gain lost;
            - E2: alpha = 0.5 vs 1, trained only if E0 shows a clearly different share profile;
            - E3: u_min 0.1 -> 0.5 mm (drops 24% of the measure, drizzle and speckle; links to §34).
            Every variant re-calibrated by gradient-norm parity, selected on validation by a criterion written
            before the runs (proposed: valext RL bias and exceedance ratio, guards on FSS@50.1 and q90 peak ratio).
            Open: which study (FM energy_qm or U-Net); on FM, the energy_qm seeds give the noise floor and should
            run first.
      - [ ] *Citations to verify before the paper* (opened in no session yet): Hadwiger's theorem, Cauchy-Crofton
            formula, straight-through estimator (Bengio et al. 2013), flow-matching marginal velocity theorem,
            energy score (Gneiting & Raftery 2007), energy distance (Euclidean case).
      - [x] *Channel sum (deterministic, 3d) vs mean (reward, d):* left as is (researcher, 2026-11-02). A constant
            factor is absorbed by the weight, and every weight is set by a per-loss gradient-norm rule, so no result
            depends on it; only a weight copied between Study 1 and the reward would be off by 3, which the
            per-loss-weight convention already forbids.
- [ ] **Test the general hypothesis across losses (DECISIONS §40).** For each competing loss (roadmap M4), measure
      before training (i) gradient share on pixels >= 20 mm (`fm_loss_intensity_share.py` /
      `reward_threshold_share.py` pattern) and (ii) share of members/predictions out of reach; prediction: at
      matched gradient norm, tail columns rank as (i)-(ii). Include an inverse-mass-weighted FM loss as the
      non-proper baseline.

### Extreme evaluation: the robustness ladder (added 2026-11-04, DECISIONS §43)
Rungs R0-R6 and the reasons are in DECISIONS §43. Each item: step -> verify.

**A. Fix the rules before any result (nothing here needs training)**
- [x] A1. *Done 2026-11-04 (u_c = 50.1 by the researcher; gauge check `scripts/data_quality/gauge_levels.py`,
      `quality_v4/gauge_levels/`, SwissMetNet on the two Swiss tiles, 6.4 M pairs, 281 stations). Both conditional
      ratios fall smoothly with level (radar >= u: median gauge/radar 0.75 / 0.60 / 0.36 / 0.21 / 0.15 at 5 / 10 / 20.2 /
      31.7 / 50.1 mm; gauge >= u: radar 3x3 / gauge 0.49 -> 0.33), as point-vs-pixel representativeness under selection
      predicts; no break at 50.1, so u_c stands. They are symmetric at 20 mm (0.36 vs 0.37) and diverge above (0.21 vs
      0.34 at 31.7, 0.15 vs 0.29 at 50.1), with radar >= u hours unconfirmed by the gauge (< u/4) rising 12% -> 57% while
      misses stay ~10% to 31.7 mm: the radar target reads somewhat heavy above ~30 mm (inference; hail is the usual
      cause). ODYSSEY and NIMBUS alike over CH. Weak at the level that matters: 23 pairs at 50.1 mm.
      *DWD (German gauges, 2026-11-04; `quality_v4/gauge_levels_dwd/`, 8.9 M pairs, 1,452 stations, tile-hours with
      max >= 10 mm), shifted window:* ODYSSEY radar >= u: gauge/radar 0.89 / 0.82 / 0.72 / 0.63 / 0.58 at 5 / 10 /
      20.2 / 31.7 / 50.1 mm, unconfirmed (gauge < u/4) 7% -> 16% at 50.1 (n = 56); gauge >= u: radar 3x3 / gauge
      0.79 -> 0.53, misses 1% -> 10%. Smooth and nearly symmetric: **over Germany the ODYSSEY tail holds to 50 mm**, so
      u_c = 50.1 is supported on 2.4x the Swiss sample; the Swiss heaviness above 30 mm (n = 23) is regional (Alps).
      NIMBUS reads heavy at the top: radar >= u gauge/radar 0.70 -> 0.26 at 50.1, unconfirmed 5% -> 33% (58% at 80,
      n = 12), while it misses no heavy gauge hour (radar 3x3 / gauge ~0.7, misses 0%), and it has 3.5x more >= 50 mm
      hours than the gauges at the same points (70 vs 20; ODYSSEY 56 vs 125). This is the quantitative support for
      the gauge-anchored NIMBUS tail scoring (§43).* Fix u_c: count test days above 50 / 60 / 80 / 100 mm (tile max, screened v4), and the gauge agreement at
      each level on ODYSSEY hourly sums. Write the value and the counts into DECISIONS §43 -> verify: >= ~100 test
      days above u_c, written down before A2 runs.
      *Counts 2026-11-04 (screened v4 lists; tile-hours / days with tile max >= u):*

      | u (mm) | test | test days | nimbus days | val days | train tile-h | removed: day x 3x3 tiles | tile-hour only |
      |---|---|---|---|---|---|---|---|
      | 50.1 | 2,383 | 305 | 569 | 205 | 14,067 | 17.5% | 1.08% |
      | 60 | 1,458 | 258 | 521 | 173 | 8,974 | 13.5% | 0.69% |
      | 80 | 559 | 171 | 389 | 131 | 4,156 | 8.1% | 0.32% |
      | 100 | 249 | 109 | 303 | 94 | 2,090 | 4.8% | 0.16% |
      | 125 | 98 | 60 | 197 | 53 | 884 | 2.6% | 0.07% |

      By the day rule, u_c <= 100 mm. Gauge agreement per level still open (needs B2).
      **Proposed amendment to §43 (pending the researcher):** remove only the tile-hours >= u_c, not day x 3x3
      blocks. The v4 splits are blocked by ISO week, so no held-out storm has training data from its week, and
      H3 needs only that no training target holds a pixel >= u_c, which removing those tile-hours guarantees.
      The 3x3-day block would remove 8.1% of train at 80 mm (5.9% at +-6 h), forcing a random-drop control;
      tile-hours alone remove 0.32% and need none.
- [x] A2. *Done 2026-11-04 (tile-hours only, DECISIONS §43 amendment): `full_train_cut50.1.txt` (no row >= 50.1,
      1.08% removed) and the control `full_train_randdrop50.1.txt` (same count, random) in `patches_v4_adv/meta/`.*
      Cut lists: drop every (day x tile + 8 neighbours) block of train with tile max >= u_c, write
      `full_train_cut<u_c>.txt` -> verify: no train tile-hour >= u_c remains; report the removed fraction; add a
      size-matched random-drop control if it is > ~1%.
- [x] A3. *Done 2026-11-04 (`scripts/data_quality/cut_input_range.py`, `quality_v4/cut_input_range/`), u_c = 50.1:*
      held-out test inputs have coarse max q50 6.6 mm (NIMBUS 6.9); only 0.5% exceed the largest cut-train input
      (29.4 mm) and 4.2% its q99.9 (20.1 mm); target / coarse max q50 10.3. So R4 asks for an unfamiliar fine peak
      from a familiar coarse field, not for input extrapolation. One train input has a 191 mm coarse max (artefact).
      Input check: coarse-input maximum of the above-u_c test patches against the training distribution of
      coarse maxima -> verify: one histogram, and the share of above-cut inputs that are themselves out of range.
- [x] A4. *Done 2026-11-04: `notes/event_table.csv` (`scripts/dataset_v2/event_table.py 50.1`): 18 events in
      R1|R4, 10 in R1 only, R2 3 (Boris R2|R5), R3 8, R3|R5 8, 5 MCH events not scored (train/val); showcases marked.*
      Showcases and appendix table frozen: C1 Misox, C2 Boris + MCH 36, C3 MCH 64 (§43); table of every event in
      both catalogues with split, rung, tile max -> verify: committed before any R2-R5 output exists.

**B. Data for R2 and the independent truth**
- [ ] B1. *Running 2026-11-04: ODYSSEY scan of the 101 days (`quality_v4/hourly_odyssey_paired/`, ~4 h), then
      `scripts/hpc/run_paired_build.sh` (meta, store, target, gamma -> `patches_v4_paired`).* Paired store: run the v4 hourly pipeline (screen, hourly sum, advection correction, store, gamma) on the
      ODYSSEY originals 2024-07-05..10-30 (`raw/OPERA_orig_postswitch/`) for the same tile-hours as NIMBUS -> verify:
      tile-hour counts per product; Boris and MCH 36 present in both; check how the 150 mm/h cap on the ODYSSEY
      copies interacts with the v4 screen.
- [ ] B2. *(Running 2026-11-04: `scripts/data_quality/fetch_smn.py` -> `/home/fquareng/work/data/extremes/MCH/smn/`,
      all ~300 stations of both open networks, 2010 -> now, log `.../MCH/fetch_smn.log`. Checked on LUG: the
      hourly value at T equals the sum of the 10-min values stamped T-50..T exactly, so both are end-of-interval
      stamps and gauge hour T matches radar hour T.)* Gauges: fetch SwissMetNet `rre150z0` / `rre150h0` (STAC `ch.meteoschweiz.ogd-smn`, `ogd-smn-precip`) for
      the 72 listed stations, event windows +-1 day, plus the Swiss events of our catalogue; map stations to radar
      pixels with `src.data.geo` -> verify: hourly gauge sums equal the sum of the 10-min values; the gauge-hour
      convention matches ACRR (H-45..H vs the gauge's end-of-interval).
- [ ] B3. CombiPrecip: request the hourly reanalysis (CPCH) archive for the event days 2020-2026 via the MeteoSwiss
      contact form; meanwhile check the licence of the Swiss Data Cube copy. Ask about the `TI*` stations
      (20 of 92 not in open data).
      *Noted 2026-12-01: MeteoSwiss is releasing it openly through MLCast* (mlcast-community/mlcast-datasets#53,
      repo `mlcast-community/mlcast-dataset-MCH-rad4alp`, maintainer Daniel Wolfensberger). Products RZC, CPC60
      (= CombiPrecip hourly, mm) and CPC5, 1 km, EPSG:2056, 2016-2026, CC BY 4.0, zarr on EWC under
      `mlcast-source-datasets/.../CH-rad4alp/v1.0.0/`. Not uploaded yet (EWC storage/incident). When it lands, it
      replaces the request above. Use: OPERA v4 vs CPC60 on the Swiss tiles, same pixel-hours (as RADKLIM over DE),
      to test the A1 Alpine heaviness above 30 mm (n = 23 gauge pairs), and as the structural reference over CH.
      Caveats: not independent of SwissMetNet (CPC is kriged on those gauges) nor of OPERA's Swiss radars, so it
      counts as one confirmation with the gauges, not two; check the hour-stamp convention against ACRR H-45..H;
      remap conservatively to 2 km via `src.data.geo`.
- [x] B4. Storm Sabine (`_id` 1): 15 of 96 tile-hours, max 0.015 mm. *Explained 2026-11-04: not a screen failure.*
      The MCH window (2020-02-07 23:00 .. 02-09 23:00 UTC) is the wind phase; the CH tiles are dry in the hourly
      scan (mostly < 1 mm, at most 6.3 mm). The front's rain arrives on 02-10, after the window. The lists sample
      tile-hours by intensity stratum, so dry hours are thinned (15 of 96 kept). The scan has an isolated 100.1 mm
      hour at 2020-02-10 00 UTC between 4.0 and 3.7 mm: no day-boundary bug (00 UTC hours have 4 frames and the
      lowest >= 50 mm share of the day; isolated >= 50 mm spikes are 2% of >= 50 mm tile-hours, at all hours), so it
      goes to the B5 gallery as a likely artefact.
- [ ] B5. *First pass 2026-11-04 (`scripts/data_quality/heldout_tail_check.py`, `quality_v4/heldout_tail_check/`):
      isolated single-hour spikes are 1.8% of test and 0.4% of NIMBUS tile-hours >= 50.1, none >= 150. But among the
      48 largest held-out tile-hours (all but one NIMBUS) about a third are clear errors the screen misses: radial rays
      and wedge sectors (e.g. (768,1280) 2025-07-09 05-07 UTC, (128,384) 2025-01-06) and stationary single-pixel
      spikes persisting over hours ((768,1280) 2026-03-31/04-01, 314-358 mm). Random sample: ~4-5 of 48 suspect.
      Decision (DECISIONS §43 amendments): gauge-anchored tail scoring for R3/R5; no NIMBUS rule (a threshold on
      `n_persist` would reject real storms; `n_ray` is silent; the tail is spread over 37 radars).* Look at every held-out tile above u_c (test and NIMBUS) and the 2022-08-19 179 mm tile, for clear errors
      only (§17) -> verify: a gallery and a rejection count by intensity bin.

**C. Evaluation code**
- [x] C1. *Done 2026-11-04 (`src/evaluation/conditioning.py`, keys `conditioned`, arrays in `eval_extremes.py`;
      tests `tests/test_conditioning.py`). Smoke test on 2,560 `extremes_val` patches, bicubic: the observation- and
      the input-selected sets (127 each) share only 27% of their cases.* Input-conditioned selection in `eval_extremes.py` (cases chosen by the coarse-input maximum), and
      false-alarm rates -> verify: on the identity model (prediction = target) false alarms are 0 and the
      input- and observation-conditioned scores are perfect.
- [x] C2. *Done 2026-11-04 (`twcrps_mean`, `twcrps_extreme`).* Threshold-weighted CRPS for the FM ensembles (and the weighted MAE for deterministic models) -> verify:
      reduces to CRPS with a unit weight; matches a closed form for a Gaussian ensemble.
- [x] C3. *Done 2026-11-04: `eval_extremes.py --gauge_pixels /home/fquareng/work/data/extremes/MCH/gauge_pixels.csv`
      (1,827 SMN + DWD stations; DWD pixels match `src.data.geo` exactly) writes prediction / target at each station
      pixel; NIMBUS evaluable with `--split nimbus`. DWD 10-min data 2010-2025 is already in `validation/gauges/raw`.
      Smoke test pending a free core.* Gauge verification: pixel containing the gauge and its 3x3 maximum, against the gauge hour -> verify:
      on the radar target itself it reproduces the §22 radar-gauge agreement.
- [x] C4. *Code done 2026-11-04 (`scripts/evaluate/analogue_distance.py`; self-distance 0 checked); test-split run
      in `quality_v4/analogue/`. Result: removing the above-cut training rows leaves the nearest-analogue distance
      in coarse-input space unchanged (median cut/full ratio 1.00 in every intensity bin, 16,938 test cases >= 20.2),
      because above-cut inputs look like below-cut ones (A3). The distance grows with intensity (q50 1.78 at 20-50 mm,
      2.36 at >= 100) whatever the reference. So coarse-input space cannot grade how unseen a case is for R4; that
      needs a target-space distance (normalised gamma, RESEARCH_NOTES §3 Q5), an evaluation-only diagnostic.*
      Analogue distance (O7) per test case: distance to the nearest training case in coarse-input space ->
      verify: zero for a training case scored against the training set.

**D. Models (inputs to R4)**
- [x] D1. *Done 2026-11-04: threshold 6.0e-5 by the §16 rule.* Study-1 choice (form and weight) by the §16 rule, after the qm 7.7e-3 eval.
- [x] D2. *Done 2026-11-04: `MINKOWSKI_CHANNEL_WEIGHTS` (default [1,1,1]); tests `tests/test_minkowski_channels.py`
      (unit weights reproduce both forms; area-only invariant to shuffling the prediction's pixels, full loss not).
      Its weight still needs a rule (decision pending).* Area-only Minkowski variant (perimeter and Euler weights 0); not in the code yet -> verify: unit weights
      reproduce the current loss; area-only equals the W1-type form of DECISIONS §13 on a synthetic pair.
- [x] D3. *Changed 2026-11-04: all four competitors, each at parity with Minkowski 6.0e-5. SSIM floor fixed and
      optical-flow fallback made visible (`tests/test_competing_fixes.py`); weights from the parity audits in the
      R4 queue.* One competing loss at a verified-active weight (M4; fix SSIM or take spectral at its parity weight).
- [ ] D4. Study 2: dist_qm_ret result (running), then energy_qm 3 seeds. *dist_qm_ret done 2026-11-05 (§42, reserve
      model); energy_qm seeds still open.*

**E. Training for R4** (after A1-A2, D1-D3)
- [x] E1. *Queued 2026-11-04 (`scripts/hpc/run_r4_queue.sh`, starts after tonight's chain): parity audits, then 21
      runs (seed-42 pair MSE/Minkowski cut first). See DECISIONS §43 amendments for the list.*
      *Status 2026-11-16: 18 cells trained and evaluated on val (§3b): MSE and Minkowski full/cut s42 and s43, MSE
      random-drop, area-only full/cut, SSIM full/cut, wet area cut, spectral full/cut at 0.15 and the full-arm bracket
      0.05 / 0.015. Still to run (`run_r4_queue.sh`): wet area full, optical-flow pair, the four s44 runs.*
      *Update 2026-11-16: all 25 cells done (R4_QUEUE_DONE 2026-11-14) and evaluated on val and on the FM subsets;
      optical flow dropped (§3b); spectral w = 0.03 started and stopped (Baselines v2, G0).* Cut runs: MSE, Minkowski, Minkowski area-only, competing loss; 3 seeds each (~20 h per run, ~10
      GPU-days) -> verify: startup lines (loss, weight, train list = cut list, GPU).
- [x] E2. FM base model on the cut list, sigma_r recomputed for its backbone, then energy_qm on top -> verify: the
      `config FM_RESIDUAL_SCALE` line. Cost of the FM base run to be measured.
      *Done 2026-11-19 (E3 step 3): sigma_r 0.012146 (full 0.012668), startup line `config FM_RESIDUAL_SCALE=0.01215`;
      ~1 h 53 min per epoch on node32, early stop at epoch 37 (best val_fm 0.2406 at 32), ~3 days in all. energy_qm on
      the cut list is E3 step 4 (`mink_cut_s42`).*
- [ ] E3. *Queued 2026-11-12 (`scripts/hpc/run_fm_r4_queue.sh`, worktree `fm-r4`, log `logs/fm_r4/queue.log`;
      starts when the U-Net R4 queue prints R4_QUEUE_DONE, ~2026-11-14).* FM R4: the U-Net R4 loss comparison as
      reward fine-tunes of the FM model. Rows per arm: control (w=0), Minkowski (energy_qm), area-only (energy,
      channels [1,0,0]), spectral, wetarea, SSIM, optical flow. The competing rewards are energy scores
      (`REWARD_MODE` spectral / wetarea / ssim / opticalflow, `tests/test_spectral_reward.py`): L1 distances, so
      proper, except SSIM (1-SSIM is not a metric). Weight: gradient-norm parity with retention on the full arm
      (DECISIONS §41, as energy_qm), reused on the cut arm. Smoke parities at w=1 (2 batches): wetarea 13, SSIM 28,
      optical flow 34, area-only 29; spectral 15 in log1p space, ~6.4x more in the log-normalised space used now.
      Order: (1) full arm seed 42, 5 new rows; (2) U-Net R4 rows on valext/valsub; (3) sigma_r for the cut backbone
      (r4_mse_cut_s42; `residual_stats.json` backed up and restored) and the FM base on the cut list (~2.6 d);
      (4) cut arm seed 42, 7 rows; (5) seeds 43/44 for control and Minkowski, both arms. Each row is evaluated on
      `val_extremes1024` and `val_subset4096` at u=50.1, M=16, from `fm_mink_latest.pth` -> verify per row: startup
      lines (`config FM_RESIDUAL_SCALE`, reward mode, channel weights), then activity (own-reward drop vs control),
      anisotropy, exceedance ratio, RL bias against fm_energy_ctl on the same subset.
      *Status 2026-11-16: (1) spectral, area, wetarea, SSIM full s42 done; **optical flow dropped** (researcher; its
      teacher is the coarse input, §3b): the full-arm run was stopped at epoch 5/10 and `opticalflow_cut_s42` is
      marked DROPPED in `logs/fm_r4/done.txt`, so the cut arm has 6 rows. (2) done on node40
      (`node40_r4_subset_evals.py`); clean FM full list evaluated as `fm_r4_clean_full`. (3) started 10:54 on node32
      GPU 1 (sigma_r, then the FM base on the cut list, ~2.6 d).*
      *Status 2026-11-20: (3) done 2026-11-19 10:45 (E2); `clean_cut` evaluated on valext and valsub. (4) `ctl_cut_s42`
      started 11:57, killed in epoch 2 by the node32 reboot (2026-11-19 14:09); queue relaunched 2026-11-20 08:56 with
      the GPU by UUID (§0), `opticalflow_full_s42` marked DROPPED in `done.txt` so it is not retried. The relaunch also
      evaluated the four G2 full runs on valext/valsub (step 2 picks up new lines of `r4_queue_done.txt`).
      `ctl_cut_s42` restarted 09:03, startup verified (sigma_r from config, reward mode energy w 0, packed read path,
      our GPU, cores 4-11). Left: `mink_cut_s42`, `area_cut_s42`, then seeds 43/44 for control and Minkowski, both
      arms: 9 fine-tunes at ~11 h each plus evals, ~4-5 days. node32 NFS 2026-11-20 09:05: CLOSE 116/s, DELEGRETURN
      111/s while another user's CPU jobs ran; our processes read only the packed part files (attribution is an
      inference: the counter is per node).*
      *Status 2026-11-21: `ctl_cut_s42` and `mink_cut_s42` done (10 epochs each) and evaluated. **Area-only aborted in
      both arms.** At its parity weight 41 the reward-hacking guard stopped `area_full_s42` (2026-11-15, peak ratio
      1.204 > 1.150) and `area_cut_s42` (2026-11-21, 1.401 > 1.164) after epoch 1. The trainer exits 0 on an abort
      and writes its checkpoints, so the queue marked both done and evaluated 1-epoch models: the FM area-only rows on
      valext/valsub (`fm_r4_area_{full,cut}_s42`) are not usable. Every other s42 fine-tune ran 10 epochs (optical
      flow 5, stopped by hand). The remaining queue steps are control and Minkowski only (neither has tripped the
      guard), so the running script is left unedited; any new FM queue must check for `ABORT: reward hacking`.
      Bracket below parity (DECISIONS §16, {λ*/3, λ*/10} = {14, 4.1}), seed 42, channels [1,0,0], on node32 beside the
      queue (both share the card, so each runs slower): `scripts/hpc/run_fm_area_bracket.sh` (fm-r4), log
      `logs/fm_r4/area_bracket.log`, results `logs/fm_r4/area_bracket.txt` (PASS / ABORT per run). Order: full@14; if
      it passes, cut@14 then full@4.1; else full@4.1 then cut@4.1. Passing runs are evaluated as `fm_r4_area_*_w*`.
      Started 13:17, startup verified (sigma_r from config 0.01267, w_reward 14, channels [1,0,0], packed read path,
      our GPU, cores 4-11). -> verify: guard pass, then activity (own-reward drop vs `ctl`), anisotropy, exceedance
      ratio, RL bias against control on the same subset. Queue: `ctl_full_s43` from 11:53, 7 seed runs after it.*
      *Status 2026-11-23: **the area-only bracket aborted at both weights** (`logs/fm_r4/area_bracket.txt`, done
      11-21 22:49): full@14 peak ratio 1.200 after epoch 1, full@4.1 1.142 after epoch 1 (pass) then 1.217 after
      epoch 2; per the bracket rule the cut arm was not run. Guard baseline: clean reference peak ratio 0.851 ->
      bound 1.150. The overshoot hardly changes over a 10x weight range (1.204 / 1.200 / 1.217 at 41 / 14 / 4.1), so
      the reward weight does not set it (inference); candidates are the area channel itself and the guard bound.
      No FM area-only row exists; decision pending (researcher). Seed queue: `ctl_full_s43`, `mink_full_s43`,
      `ctl_cut_s43` done and evaluated; `mink_cut_s43` running from 11-23 06:54, then 4 seed-44 runs (~11-25/26).
      valext, ctl vs Minkowski: full s43 exc. ratio 0.221 vs 0.759, hit 0.241 vs 0.524, FSS@50.1 0.404 vs 0.548;
      cut s42 0.132 vs 0.297 (ctl cut s43 0.158). mink_full_s43 on valsub has peak ratio (ext.) 0.82 against ~0.45 for
      every other FM row: the overshoot signature, so look at its panels before using it. The control is below clean
      FM in both arms (full exc. ratio 0.221 vs 0.276), so compare Minkowski with the control, not with clean FM.*

**F. Scoring (test touched once per final model)**
- [ ] F1. R0, R1, R3 for every final model; R2 on the paired store.
- [ ] F2. R4 and R5 for the full and cut models; degradation per rung with day-block intervals and the
      leave-period-out variant; observation- and input-conditioned scores side by side.
- [ ] F3. Gauge verification for the showcases and every MCH rain event outside train.
- [ ] F4. Figures: one panel set per showcase (input, target, each model, gauges); the appendix event table.
- [ ] (R6, DPC Italy: only if R4 is positive.)

### Baselines v2: one row per rival explanation (added 2026-11-16, DECISIONS §44)
Each row answers one cheaper explanation of the Minkowski gain a referee will raise: (1) tail reweighting,
(2) distribution matching, (3) spectral texture, (4) neighbourhood verification, (5) "a topology loss does it",
(6) "post-hoc correction does it". Same protocol as R4: seed 42, full and cut lists, weights by gradient-norm parity
(DECISIONS §9 / §41) and the bracket rule (active MAE >= 1.01x vanilla, MAE <= 1.05x, anisotropy <= 1.2x, false
alarms <= 1e-3), Minkowski-style grids truncated below the cut in both arms (§43), evaluated on val (172k) and on
val_extremes1024 / val_subset4096, field panels looked at before any row is believed. Each item: step -> verify.

**G0. Drops and the running runs**
- [x] Dropped from the comparison and from the paper, appendix included (researcher, 2026-11-16): SSIM, wet area,
      optical flow and unwindowed spectral (U-Net and FM). Their finished results stay stored, not reported: eval
      summaries in `eval_results/{extremes,backbone}/v4adv_val*/r4_{ssim,wetarea,opticalflow,spectral}_*` and
      `.../fm_r4_{ssim,wetarea,spectral}_full_s42`, checkpoints in the worktrees' `runs/`.
- [x] Unwindowed spectral w = 0.03 (full s42, cut s42, full s43 on node40) stopped 2026-11-16 ~12:00 after ~1 h,
      before any epoch finished; partial run dirs `UNet_Ana_20261116_{105348,105418,112806}` (rtx6000 worktree)
      are not in the done list. node40 GPUs 0-2 free for G2.
- [x] FM queue cut arm: `ssim_cut_s42`, `wetarea_cut_s42`, `spectral_cut_s42` (and `opticalflow_cut_s42`) marked
      DROPPED in `logs/fm_r4/done.txt`; the old queue's cut arm is now control, Minkowski, area-only. The windowed
      spectral row comes with G3 -> verify at step 4 (~2026-11-19): `queue.log` prints "done already" for them.

**G1. Code (no GPU; each with a test in `tests/`)**
- [x] `wmse`: MSE with per-pixel weights rising with the target intensity, inverse exceedance frequency of the
      hourly threshold grid (the radar-nowcasting "balanced MSE" form, re-derived for hourly levels), as the
      auxiliary term. -> verify: constant weights reproduce MSE; zero at pred = target; report its gradient share by
      intensity next to Minkowski's (§40 tool) so the reader sees whether the tail emphasis is comparable.
      *Done 2026-11-16 (code + tests; the gradient share comes with the G2 parity audit).* Weights 1/P(Y >= u_k) at
      the bin floor, P from the list's gamma areas with the trainer's half-wet sampling, grid truncated < 50.1 in
      both arms: full P(>=0.1) 7.9e-2 ... P(>=31.7) 1.17e-5 (weights 12.7 ... 8.5e4); cut 7.8e-2 ... 2.84e-6 (top
      weight 3.5e5, 4x the full arm's: each arm uses its own list, as a practitioner would). The dynamic range
      (8.5e4 vs ~30 in the hand-set nowcasting weights) is the strongest form of rival (1); watch for overshoot.
- [x] `quantile`: pinball loss at tau (default 0.95) as the auxiliary term. -> verify: on a synthetic sample the
      minimiser is the tau-quantile. *Done 2026-11-16 (network space; the quantile is equivariant under the map to mm).*
- [x] `SPECTRAL_WINDOW: hann` for the spectral loss and the spectral reward (default none = current behaviour).
      -> verify: on a synthetic field, adding an edge spike lowers the unwindowed loss and not the windowed one;
      zero at pred = target. *Loss done 2026-11-16 (symmetric Hann, zero on the edges: the edge spikes leave the
      windowed loss exactly unchanged while lowering the unwindowed one 0.045 -> 0.040). The reward is the mode
      `spectral_hann` (not a config key, so the log line names it).*
- [x] `fss`: soft multi-threshold, multi-window FSS loss, mean of (1 - FSS) over thresholds (the hourly grid, or a
      subset) and windows (5, 11, 21). -> verify: zero at pred = target; tends to the evaluation FSS
      (`src/evaluation`) as the sigmoid temperature -> 0. *Done 2026-11-16: sigmoid((x - u)/(T u)), T = 0.1, hard
      target indicator, grid truncated < 50.1; equals the evaluation FSS to 1e-4 at T = 1e-5.*
- [x] `ph`: persistent-homology loss (gudhi cubical complex, superlevel filtration; Wasserstein distance between the
      H0 and H1 diagrams of prediction and target; gradient through the critical pixels). -> verify: zero for
      identical fields, finite gradients, and a timing gate: it runs only if one training batch costs < ~2x an MSE
      batch on node40's 6 CPUs (else it stays a cost argument in the text).
      *Code done 2026-11-16; timing gate FAILED.* gudhi takes ~54 ms per 128x128 wet field (one core), ~110 ms
      per patch with prediction and target; a half-wet batch of 128 costs 14.5 s on one core, about the same at
      min persistence 0, 0.05 or 0.2 (the persistence computation dominates, not the matching). Best case
      (target diagrams precomputed, 6 cores) ~1.15 s per batch on top of the 0.43 s step = ~3.7x an MSE step
      (~7 days per run). Dropped from G2 (researcher, 2026-11-16); moved to G6, an end-of-project option.
- [x] Quantile mapping post-processor (`scripts/evaluate/quantile_map.py`): global empirical QM fitted on train
      predictions vs train targets (the cut list for cut models), multiplicative extrapolation above the top fitted
      quantile, applied in `eval_extremes.py`. -> verify: QM of the target is the identity; on train the mapped
      marginal equals the target marginal. Note for the text: fitted on the cut list it can only extrapolate.
      *Done 2026-11-16 (`src/evaluation/quantile_map.py`, `tests/test_quantile_map.py`).* Marginals as log1p
      histograms (zeros apart), levels to 1 - 1e-6 but only where >= 100 pixels lie above (the top level sets the
      extrapolation ratio), map interpolated in log1p. Run: `quantile_map.py sample <train list> <subset> --n 16384`
      -> `eval_extremes.py <cfg with TRAIN_METADATA_FILE=subset> --split train --qm_hist h.npz` (FM: --ensemble 1)
      -> `quantile_map.py fit h.npz qm.json` -> any eval with `--qm qm.json` (applied to the prediction or to every
      FM member). Smoke-tested end to end with bicubic on 512 patches.
- [x] FM rewards: `pixel` (energy score of the field in log-normalised space, = ensemble CRPS per pixel), `pixel`
      with inverse-mass weights (threshold-weighted CRPS), `fss`, windowed `spectral`. -> verify: with M = 1 each
      equals its U-Net loss; fair normalisation; finite gradients (as `tests/test_spectral_reward.py`).
      *Done 2026-11-16 (`reward_finetune.py`, tests in `tests/test_baselines_v2.py`).* Modes `pixel` (= pixel-mean
      fair CRPS, checked by brute force; M = 1 is the network-space MAE), `pixel_tw` (proper threshold-weighted
      CRPS: the pixel energy score of v(x), v the chaining function of the wmse weights 1/P(Y >= u_k) in network
      space -- weighting by the observed value would be improper), `fss` (M = 1 is the U-Net loss exactly;
      member pairs use the soft indicator on both sides; 1 - FSS is not a metric, so propriety is not
      guaranteed), `spectral_hann` (M = 1 is the windowed U-Net loss). `pixel_tw` and `fss` need
      `configure_pixel_rewards(config, mode)`, called by the trainer, `grad_norm_terms.py` and
      `diagnose_coupling.py`; unconfigured they raise. Grid truncated below MINKOWSKI_MAX_THRESHOLD, as the U-Net.

**G2. U-Net runs (node40 GPUs 0-3, ~46 h each)**
- [x] Parity audits at the vanilla checkpoint for wmse, quantile, fss, windowed spectral -> `weights.json`.
      *Done 2026-11-18 11:56* (node40, after the NFS stall of §0 blocked the 11-16 attempts):
      `radar-day-exclusion/eval_results/gradient_audit/2026-11-16_v2_parity/weights.json`, target Adam share 5.30
      (Minkowski at 6.0e-5, as R4). Weights: wmse 4.3e-4, quantile 0.068, fss 2.1e-4 (grids truncated below
      50.1 mm), spectral_hann 0.51 (unwindowed spectral was 0.15). Jackknife rel. SE 2.6-4.3%. Noise-corrected
      cosine with MSE: wmse +0.04, quantile -0.13, fss +0.09, spectral_hann +0.28.
- [ ] Full and cut, seed 42: wmse, quantile, fss, windowed spectral (bracket if its parity weight hacks):
      8 runs, ~5 days on 4 GPUs. -> verify: startup lines (loss, weight, list, GPU UUID); bracket rule;
      val + FM-subset evals; panels.
      *Launched 2026-11-18 15:13* (`rtx6000` worktree `logs/node40/launch_g2.sh`, code `cd9770c`): one round per
      GPU, full then cut, labels `r4_{wmse,quantile,fss,spectral_hann}_{full,cut}_s42` on GPUs 0/1/2/3, logs
      `logs/node40/round_g2_gpu<g>.log` and `cell_<label>.log`. Startup verified: loss, weight from the command
      line, 13 thresholds < 50.1 for wmse/fss, Hann window for spectral, `[store] packed read path`, one GPU each,
      all processes on CPUs 0-5, node40 NFS 0 CLOSE/s. Full runs `UNet_Ana_20261118_{151313,151343,151413,151446}`;
      ~1.2-1.5 h per epoch at the start, so ~3 days per GPU for both cells.
      *Status 2026-11-20: all four full runs ran 25/25 epochs (done 11-20 00:30-07:17) and are evaluated on val (§3b)
      and on valext/valsub (by the node32 FM queue). Cut runs started 11-20 00:30-07:18
      (`UNet_Ana_20261120_{003042,004843,071846,004443}` for wmse, quantile, fss, spectral_hann), expected 11-21.
      spectral_hann at its parity weight 0.51 looks like hacking (false alarms 1.4%, RL bias 13): look at the panels,
      then bracket. fss: exceedance ratio 0.49, false alarms 0.39% (9x Minkowski): look at the panels first.*
      *Status 2026-11-21: wmse cut (early stop, epoch 23), quantile cut and spectral_hann cut (25/25) done and
      evaluated on val (§3b); fss cut at epoch 19, due ~11-21 evening.*
      *Windowed-spectral bracket launched 2026-11-21 13:27 (researcher: parity 0.51 hacks in both arms), DECISIONS §16
      below parity: {0.51/3, 0.51/10} = {0.17, 0.051}, both arms, seed 42, grid truncated below 50.1 as G2
      (`rtx6000` worktree `logs/node40/launch_g2b.sh`, code `cd9770c`). Labels `r4_spectral_hann_{full,cut}_s42_w{0.17,
      0.051}`: GPU 0 full@0.17 (`UNet_Ana_20261121_132752`), GPU 1 cut@0.17 (`UNet_Ana_20261121_132823`), GPU 3
      full@0.051 after the QM rows, GPU 2 cut@0.051 after the G2 fss round prints ROUND_DONE (so the fss eval is not
      refused). Logs `logs/node40/round_g2b_gpu<g>.log`, `cell_<label>.log`. Startup verified for the 0.17 pair:
      spectral [hann window], w from the command line, train list per arm, packed read path, CPUs 0-5, node40 NFS
      0 CLOSE/s. ~33 h per run; all four evaluated on val by ~11-23/24. -> verify: §16 rule (best exceedance ratio with
      MAE <= +5% and anisotropy <= 1.2x vanilla), plus false alarms and RL bias against the parity point.*
      *Status 2026-11-23: all four bracket runs 25/25 and evaluated on val (§3b; not yet on valext/valsub). No weight
      is clean in both arms: 0.17 keeps the hacking signature, full@0.051 misses the activity test. fss cut done
      11-21 21:40, evaluated (§3b).* *Decided 2026-11-23 (DECISIONS §45): w = 0.051, both arms, reported as gamed
      (centre spikes at every weight, §3b). Its valext/valsub evals are not run yet (the scorecard needs them).*
- [x] QM rows (eval only): MSE + QM, both arms.
      *Launched 2026-11-21 13:27 on node40 GPU 3 (`scripts/hpc/node40_qm_rows.sh`, rtx6000 worktree; outputs
      `logs/node40/qm/`).* Per arm: 16,384 rows sampled from the arm's train list (`fit_<arm>.txt`), train-split
      histograms of the MSE s42 model (`r4_mse_full_s42_v100` / `r4_mse_cut_s42`), map `qm_<arm>.json`, then
      `eval_extremes --qm` on val, valext and valsub as `r4_mse_qm_{full,cut}_s42`. `eval_backbone.py` has no `--qm`,
      so these rows have no MAE column (anisotropy and the tail columns come from `eval_extremes`). The cut map is
      fitted on the cut list and can only extrapolate above u. -> verify: QM ratio printed at load; mapped train
      marginal = target marginal (tests); then the rows against MSE.
      *Done 2026-11-21: `r4_mse_qm_{full,cut}_s42` evaluated on val, valext and valsub (val rows in §3b).*

- [ ] **η-learning baseline (added 2026-11-25; Chang & Sapsis 2026, DECISIONS §51).** U-Net, MSE + lambda * tail-W1 on
      the patch maximum against a reference law nu0, both arms, seed 42: W1 in quantile space, levels drawn from
      [tau, 1] with tau ~0.975, as in their Methods (eq. 15). Two reference laws:
      (a) a GEV fitted to the below-cut training patch maxima, the honest version in the cut arm;
      (b) the full-data law of training patch maxima, their "ideal nu0" (oracle; leaks the extremes into the cut arm,
          reported as such).
      lambda by gradient-norm parity like the other rivals (their own rule is the same norm balance). Code: a loss
      in `src/losses/` with a known-answer test in `tests/` (W1 of two known laws). ~46 h per run on node40.
      -> verify: startup lines (loss, lambda, nu0 source, tau), activity vs MSE, patch-max PDF against nu0.
      *Built 2026-11-25 (researcher: "their setting" + IICT on a random subpool).* `src/losses/eta.py`
      (`fit_gpd` with right truncation, `ReferenceTail`, `tilted_w1`, `select_tail`, `TailSet`), `STRUCTURAL_LOSS: eta`
      in `build_structural_loss`, tail-set path in `src/trainers/unet_analytical.py` (refresh every ETA_REFRESH_STEPS,
      val geom = tilted W1 of the validation maxima against nu0) and `INIT_CHECKPOINT` (weights only, their ERM
      pre-training). Keys: ETA_POOL_METADATA_FILE (full list in both arms; the cut arm's removed hours enter as
      unlabelled inputs), ETA_REFERENCE gpd|empirical, ETA_TRUNCATE_AT (cut arm 50.1), ETA_GPD_Q0 0.95, ETA_TAU 0.975,
      ETA_POOL_SIZE 16384, ETA_REFRESH_STEPS 500 (sized below), ETA_TAIL_BATCH 32, ETA_POOL_WORKERS 2. No default weight: set
      STRUCTURAL_LOSS_WEIGHTS[eta] from a parity audit (1.9e-6, below). Tests `tests/test_eta_loss.py` (11, fail before / pass after;
      the 4 `test_losses.py` Minkowski failures are on HEAD too).
      Smoke (node40 GPU 0, cut arm from `r4_mse_cut_s42`, 0.05% data, subpool 2048, refresh 5, w 1e-4;
      `logs/eta_smoke/`, `logs/node40/eta_smoke_20261125_122959.log`): startup and refresh lines as intended, finite
      loss, the term is active (tail-set predicted maxima 17.5 -> 56 mm in 5 steps against targets ~143 mm).
      **Cost:** a 2,048-input refresh took ~30-40 s (2 workers, spawn); 65,536 every 1,000 steps would add hours per
      epoch. Size pool / refresh before the real runs.
      **Parity weight: eta 1.9e-6 (both arms), done 2026-11-25** (`logs/eta_audit/weights.json`). v2 rule: Adam share
      of Minkowski at 6.0e-5 (5.30) at `vanilla_v4` (best), 512 x 128 batches, cut-arm config (xi cap 0.2, subpool
      16,384, tail batch 32; `logs/eta_audit/audit_eta_cut.yaml`). `tools/gradient_audit.py` now refreshes the tail set
      once per checkpoint and draws a tail batch per audit batch, as training does. Adam share at lambda 1 / implied
      weight / noise-corrected cos with MSE: cut @ vanilla_v4 2.79e6 / 1.90e-6 / +0.20; full arm (untruncated nu0,
      full list) @ vanilla_v4 2.61e6 / 2.03e-6 / +0.14; cut @ the eta init checkpoint (`UNet_Ana_20261105_142458`
      latest) 1.95e6 / 2.72e-6 / +0.73 (Adam state differs; 1.4x the rule's value). Jackknife rel. SE of lambda* 2-3%.
      **The weight does not depend on the cap.** The term is an L1, so each sample's gradient is sign(pred - target),
      and at these checkpoints every tail input is below its target (tail-set mean predicted max 15.6 mm against
      targets averaging 50.2 cut / 55.8 full; w1_tail = target - pred to 0.01 mm). The 0.1 / 0.3 rows and the full arm
      therefore get the same push at the start, and the effective weight falls only once predicted maxima reach their
      targets. The smoke's w 1e-4 was 50x parity.
      **Pool and refresh: subpool 16,384, refresh every 500 steps (new defaults), sized 2026-11-25.** Two 1-epoch
      runs, cut arm (cap 0.2), w 1.9e-6, from the eta init checkpoint, 20% data (2,009 steps), node40 V100
      (`logs/eta_pool/`, `logs/node40/eta_pool{16384,65536}_20261125_19*.log`). The refresh line now logs `seconds`,
      `stale_shift` (mean change in the outgoing tail set's predicted maxima since selection) and `stale_still_tail`
      (share of the outgoing set above the new tau cutoff; test in `tests/test_eta_loss.py`, 14/14).
      - Cost: refresh 53.5 s at 16,384 and 138 s at 65,536 (~25 s fixed + ~1.7 ms per input; the full 1.3M list
        would be ~38 min). Training steps ~0.53 s, so a full-list epoch (~10,000 steps) is ~90 min of steps: refresh
        every 500 at 16,384 adds ~18 min (+20%), every 250 adds +40%, 65,536 every 1,000 adds +26%.
      - Staleness: at 16,384 / 250 steps, 98.5-99.8% of the outgoing set is still in the tail; at 65,536 / 500,
        95.5-96.5%. The maxima move fast only at the start (stale_shift 23 mm over the first 250 steps, 34 mm over
        the first 500), then 0.1-3 mm per interval. Ranking stays valid, so refresh mostly matters in the first
        ~1,000 steps.
      - The term acts fast at parity: tail-set predicted maxima 15 -> 44-49 mm against mean targets ~50 mm within
        ~750-1,500 steps, and they oscillate (38-49 mm) after that. val_mse unchanged (0.0002). Validation tilted W1
        after the epoch: 1.42 (16,384 / 250) vs 3.65 (65,536 / 500); one seed, not attributed.
      - Why 16,384: the paper's pool is the whole auxiliary set, 9,044 inputs (226 tail samples); 16,384 is the
        same order (410 tail inputs, deepest level 1 - 0.5/N = 0.99997). A random subpool draws from the population,
        so the levels it assigns are unbiased; a larger pool lowers their noise and reaches deeper into the
        extrapolated nu0, at linear cost. 500 steps is unmeasured at 16,384 (measured at 65,536: >= 95.5%).
      **Decision needed (researcher): the honest cut-arm nu0 is badly too heavy.** Quantiles at q = 0.975 / 0.99 /
      0.999 / 0.9999 (mm): empirical full list 34.0 / 51.8 / 114.1 / 189.1; untruncated GPD on the full list (q0 0.95,
      xi 0.23) 34.1 / 51.2 / 114.4 / 221.7, so the method is sound where the data reach; GPD right-truncated at 50.1 on
      the cut list: xi 0.35-0.82 depending on q0 (0.8 / 0.9 / 0.95 / 0.97), q = 0.999 at 146-531 mm (1.3-4.6x truth),
      the default q0 = 0.95 worst (xi 0.82, 0.9999 at 3,491 mm). On synthetic GPD data the truncated fit recovers a
      but its shape scatters too (tests). Options: a different q0, a bound or prior on xi, their tail cutoff gamma
      (SI §6.5, Q(q(1-gamma))), or report it as the misspecified-nu0 row (their SI Table 2 is the same question).
      *Decided 2026-11-25 (researcher): cap xi, cut arm xi <= 0.2, sensitivity rows 0.1 and 0.3.* Why this is a choice,
      not a fix: the truncated likelihood prefers a heavy tail (fixing xi = 0.2 costs 84 log-likelihood units at
      q0 0.95), so the cap always binds and sets the extrapolated tail; my reading (untested) is that 21-50 mm is
      pre-asymptotic and decays more slowly than the tail above the cut. The value must come from outside the
      withheld extremes (the full-list xi 0.23 uses them): source to be cited [CITE?: GPD shape of hourly
      precipitation extremes], or SwissMetNet gauge hourly maxima. `ETA_GPD_XI_MAX` (`fit_gpd(xi_max=)`: xi fixed at
      the cap, sigma its profile optimum; startup line says "xi cap 0.2 binding"); tests 13/13. Cut-arm nu0 quantiles
      at q = 0.975 / 0.99 / 0.999 / 0.9999 (mm), truth 34.0 / 51.8 / 114.1 / 189.1: cap 0.1 31.3 / 44.1 / 81.7 / 129.0;
      cap 0.2 32.2 / 46.8 / 97.7 / 178.4; cap 0.3 33.2 / 50.1 / 120.1 / 259.8. Full arm: untruncated fit, no cap (its
      MLE 0.23 would bind a 0.2 cap). Runs: cut arm xi 0.1 / 0.2 / 0.3 plus the full-arm gpd and the empirical oracle.
      *Sources for the cap (searched 2026-11-25; only what was opened is cited):*
      - Papalexiou & Koutsoyiannis (2013), WRR 49(1), 187-201, doi:10.1029/2012WR012557 (preprint PDF read): GEV shape
        of annual-maximum DAILY rainfall, 15,137 records worldwide; limiting mean 0.114, 95% interval (0.03, 0.21),
        99% (0, 0.23) after correcting for record length. Daily, so a lower bound for hourly.
      - Ailliot, Gaetan & Naveau (2026), arXiv:2601.08350 (read): 6-min Meteo-France stations, xi 0.15 (Brest) to
        0.35 (Lyon); cites a Swiss 81-station study where xi falls from 0.3 (30 min) to ~0 (daily).
      - Haruna, Blanchet & Favre (2023), WRR, doi:10.1029/2022WR033362 (PDF read): EGPD fitted to all non-zero
        intensities at 81 Swiss gauges (71 SwissMetNet), 10-min tipping buckets, >= 20 years. Summer: 75% of stations
        have xi > 0.17 at d = 1 h, only 25% have xi > 0.06 at 24 h; weak duration dependence in winter (Fig. 6, §3.1).
      - Haruna, Blanchet & Favre (2024), WRR, doi:10.1029/2023WR035902 (PDF read): EGPD IDAF on 17 years of CombiPrecip
        (radar-gauge reanalysis). At the illustrated pixel (Adelboden), summer xi > 0.1 at D = 1 h even at
        A = 1,089 km2, xi ~ 0 for D > 24 h; winter ~exponential. They stress the pattern varies across Switzerland.
      - *SwissMetNet fit (ours, 2026-11-25)*, `scripts/analysis/smn_gpd_shape.py`, output `logs/smn_gpd_shape/`:
        hourly totals (`1h` rows, 2010-2026, years >= 80% complete, >= 10 years), threshold = station quantile q of
        all hours, runs declustering with a 24 h gap, GPD MLE per station (`fit_gpd`), plus a pooled xi (common xi,
        sigma per station, grid 0.01) with a 50-replicate bootstrap over calendar years shared by all stations.
        | season, q | stations | median peaks | station xi q25 / q50 / q75 | pooled xi | boot 95% |
        | all, 0.998 | 259 | 154 | 0.10 / 0.19 / 0.27 | 0.20 | 0.17-0.21 |
        | all, 0.999 | 259 | 89 | 0.08 / 0.18 / 0.28 | 0.20 | 0.16-0.21 |
        | all, 0.9995 | 255 | 49 | -0.02 / 0.14 / 0.26 | 0.17 | 0.12-0.17 |
        | JJA, 0.998 | 256 | 48 | -0.04 / 0.11 / 0.22 | 0.13 | 0.07-0.14 |
        | JJA, 0.999 | 87 | 33 | -0.15 / 0.02 / 0.22 | 0.09 | 0.02-0.10 |
        (JJA 0.9995: no station has 30 peaks.) The bootstrap intervals sit at or below the point estimate: the pooled
        fit leans on a few years whose storms hit many stations at once (e.g. 2017-07-19, 47.9 mm/h at Adelboden), so
        dropping such a year lowers xi more than doubling it raises it; read them as "few independent years", not as
        precision. The JJA-only fits are lighter than Haruna 2023's summer EGPD (different method: EGPD on all wet
        values vs POT on cluster peaks, and JJA thresholds leave ~30-50 peaks per station), so no seasonal claim.
      Reading: the all-season gauge estimate is 0.17-0.20 across thresholds, the published hourly values are
      >= 0.1-0.17 in summer, the daily limit ~0.11, so 0.2 is the central value and 0.1 / 0.3 bracket it. Patch maxima
      (inference): the maximum over a patch keeps the tail index of the pixel values, so point-scale xi transfers;
      CombiPrecip's xi > 0.1 at 1,089 km2 is consistent. The gauges are independent of the radar archive and of the
      withheld extremes.
      *Launched 2026-11-27 12:29 on node40 (researcher: "queue both on node40").* `logs/node40/launch_eta.sh` (main
      checkout, code b4a8e71): five cells through `node40_r4_cell.sh` (new env `R4_EXTRA` for the eta keys), w 1.9e-6,
      seed 42, 25 epochs from the arm's MSE s42 checkpoint (`INIT_CHECKPOINT`), MINKOWSKI_WARMUP_EPOCHS 0, pool = full
      list, subpool 16,384, refresh 500. GPU 0: `eta_xi0.2_cut_s42` (`UNet_Ana_20261127_122945`), then `eta_xi0.1_cut_s42`;
      GPU 1: `eta_gpd_full_s42` (`UNet_Ana_20261127_123055`), then `eta_xi0.3_cut_s42`, then `eta_oracle_cut_s42`
      (empirical full-list nu0). Startup verified: cut `nu0 gpd-trunc@50.1 (xi cap 0.2 binding) xi=0.200 sigma=12.3`,
      full `nu0 gpd xi=0.230 sigma=14.3`, `w_max=1.9e-06 (from command line)` (the bar's `w=0.0000` is 4-decimal
      rounding), init from the right checkpoint, tail set 410 / 16,384, refresh 53 s. ~1.6 it/s with node40 fully
      loaded, so ~2 h per epoch and ~50 h per run: GPU 0 done ~12-01, GPU 1 ~12-03. Each cell evaluates on val
      (`v4adv_val`); the main table also needs valext/valsub (`tab_evals.py` DET rows to add).
      **Budget note:** each eta run is ERM (25 epochs, the init checkpoint) plus 25 eta epochs, twice the other rows'
      budget; this follows their protocol (ERM pre-training, then the tail term) and was the plan's ~46 h per run.
      *Results 2026-12-01 (4 of 5 cells; `v4adv_val`, u 50.1, gpd_xi_obs 0.183 in every row; radar-day-exclusion
      `eval_results/{extremes,backbone}/v4adv_val/`).* Runs: xi0.2 cut early-stopped Sat 23:37, gpd full epoch 24
      (Sun 09:10), xi0.1 cut epoch 19 (Mon 11:53, `UNet_Ana_20261129_004303`), xi0.3 cut epoch 19 (Mon 21:26,
      `UNet_Ana_20261129_101543`); oracle cut running on GPU 1 (epoch 7/25 on 12-01 11:00). Shared fields only (the
      r4 rows predate the `table` block, so no FAR / q50 / q90 / twCRPS for them):
      | row | MAE | aniso | exc. ratio | hit | FSS@50.1 w11 | RL bias |
      | MSE cut s42 (init) / s43 / s44 | 0.0445 / 0.0439 / 0.0439 | 2.32 / 1.98 / 1.90 | 0.072 / 0.055 / 0.048 | 0.022 / 0.014 / 0.021 | 0.276 / 0.214 / 0.227 | 0.393 / 0.395 / 0.549 |
      | Minkowski cut s42 | 0.0465 | 0.52 | 0.165 | 0.289 | 0.389 | 0.380 |
      | eta xi 0.1 / 0.2 / 0.3 cut | 0.0440 / 0.0441 / 0.0442 | 2.06 / 2.05 / 2.10 | 0.180 / 0.195 / 0.454 | 0.329 / 0.358 / 0.451 | 0.316 / 0.270 / 0.503 | 0.422 / 0.325 / 0.061 |
      | MSE full s42 / s43 / s44 | 0.0440 / 0.0438 / 0.0438 | 2.30 / 2.12 / 2.07 | 0.096 / 0.087 / 0.073 | 0.042 / 0.031 / 0.025 | 0.325 / 0.295 / 0.270 | 0.307 / 0.171 / 0.292 |
      | Minkowski full s42 | 0.0457 | 0.52 | 0.150 | 0.216 | 0.398 | 0.431 |
      | eta gpd full | 0.0440 | 1.93 | 0.249 | 0.397 | 0.372 | 0.106 |
      Readings:
      - *Activity rule does not apply:* MAE is flat against the init (0.0445 -> 0.0440 cut), yet exceedance and hit
        move 3-15x. The term acts on the 410-patch tail set only, which MAE (dry-pixel dominated) cannot see.
      - *xi 0.2, the cap fixed from independent data, matches or beats Minkowski on the tail at no MAE cost* (cut:
        exc 0.195 vs 0.165, hit 0.358 vs 0.289, RL bias 0.325 vs 0.380; Minkowski +4.5% MAE). It loses on FSS@50
        (0.270 vs 0.389). Anisotropy stays at the MSE level, so no filament pathology.
      - *xi 0.3 cannot be chosen on these numbers.* Its near-zero RL bias is partly a cancellation: its nu0 overstates
        the truth at q 0.9999 (260 vs 189 mm), which offsets the model's usual peak shrinkage. Picking the cap by
        validation score on the withheld extremes would tune on them. Report xi 0.2 with 0.1 / 0.3 as the bracket.
      - *Confound:* each eta run continued 25 epochs from MSE s42. Extra epochs alone are unlikely to give 3-6x
        exceedance (MSE s43 / s44: 0.05-0.07; my inference), but no matched-budget MSE run exists.
      *Main table:* eta rows added to `logs/tab/tab_evals.py` DET (`eta_xi{0.1,0.2,0.3}_s42_cut`, `eta_gpd_s42_full`;
      one arm each, `None` skips the other; `unet()` also looks in the main checkout, where these runs live). Dry run
      lists the 8 jobs as trained. Not launched yet. Add `eta_oracle` only after its cell writes CELL_DONE
      (`unet_latest.pth` exists while it trains, so `done_training` would accept it early).

**G3. FM rows (node32 GPU 1; after the cut FM base)**
- [ ] Both arms: pixel energy, weighted pixel energy, fss, windowed spectral (+ the existing control, Minkowski
      energy_qm, area-only). Full arm needs the new rows; cut arm runs the revised list. Weights by parity with
      retention. Run as a second queue that starts when the current one has written `fmb_cut.txt` and evaluated
      `clean_cut`, never by editing the running script. -> verify: startup lines, activity vs control, panels.
      *Queued 2026-11-23 (researcher: one seed per competing reward, plus a new area-only, after the seed-44 runs).*
      Area-only uses the new form `quantile_mass_max` (DECISIONS §46). Seed 42, both arms, 10 fine-tunes x ~12 h:
      `area`, `pixel`, `pixeltw`, `fss`, `spectralhann` (fm-r4 worktree `scripts/hpc/fm_g3_common.sh`). Parity + 3-step
      trainer smoke per reward, run beside the seed queue (`fm_g3_parity.sh`, log `logs/fm_g3/parity.log`, weights
      `logs/fm_g3/weights.txt`; area-only 30). Queue `run_fm_g3_queue.sh` (log `logs/fm_g3/queue.log`, done list
      `logs/fm_g3/done.txt`) launched 17:40 on node32, waits for `FM_R4_QUEUE_DONE`; it records guard aborts as ABORT
      and does not evaluate them. Evals as `fm_g3_<row>_<arm>_s42` on valext/valsub.
      *Parity done 17:54:* area 30, pixel 100, pixeltw 30, fss 3.1, spectralhann 170. All five smokes ran the trainer
      path without error, and all five tripped the guard after 3 steps (anisotropy ~3.0, peak ratio ~1.5-1.65 against a
      2-batch baseline of 1.56 / 0.92). **A w_reward = 0 smoke trips it identically (3.07 / 1.59;
      `logs/fm_g3/smoke_ctl.log`), so it is the 3-step / 2-batch smoke setting, not the rewards**; the real 10-epoch
      control and Minkowski runs read ~1.1-1.4 / ~0.8-1.0 at epoch 1. Cause not identified (no BatchNorm in the FM
      model); it does not touch the queued runs, which use 500 steps per epoch and 8 / 20 guard / val batches.
      *Relaunched 22:10* after fixing its cut-arm evals to use the cut sigma_r (DECISIONS §47); still waiting.
      *Status 2026-11-26: every full-arm row aborted at parity* (pixel, spectralhann epoch 3 on anisotropy 1.93 / 1.98;
      pixeltw epoch 3, anisotropy 2.29; fss epoch 1, peak ratio 1.96; bounds 1.85 / 1.15), and so did areatr in both
      arms (peak ratio 1.19 / 1.30, `logs/fm_trunc`). **The anisotropy aborts are mostly guard noise:**
      `logs/guard_noise/guard_noise.py` on the aborted epoch-3 checkpoints (100 batches, seeds 42-47) gives pixel
      1.35-1.47 (mean 1.43), spectralhann 1.36-1.47 (1.43), pixeltw 1.44-1.55 (1.52), against clean FM 1.36-1.49
      (1.44). The per-epoch check uses 20 batches of one member, whose clean-model mean exceeds 1.85 in ~2% of epochs
      (bootstrap of the per-batch values; single batches reach 4-7). pixel and spectralhann also logged near-identical
      guard trajectories (same seed, same val noise). The peak-ratio aborts are outside every control epoch (0.74-1.06).
      *Decided 2026-11-26 (researcher):* (a) `REWARD_VAL_BATCHES: 100` in the base energy_qm config (radar-day-exclusion
      and main), so every fine-tune from the next one on, including the queued G3 cut rows and minktr s43/s44;
      (b) pixel, pixeltw, spectralhann full rerun at parity; (c) fss and areatr: descending bracket below parity
      (§16 / §45), w/3 in both arms, w/10 only if w/3 aborts; both abort -> reported as gamed. Queue
      `fm-r4/scripts/hpc/run_fm_bracket_queue.sh` (log `logs/fm_bracket/queue.log`, done list `logs/fm_bracket/done.txt`),
      launched 10:05 on node32, waits for FM_TRUNC_QUEUE_DONE (~11-30). Order: ctl_full_s44, then per row and arm from
      the parity run's outcome (cut rows still running are classified when the queue starts: anisotropy abort at 20
      batches -> rerun, any other abort -> bracket). Evals into `v4adv_val{ext,sub}_tab`, tags `fm_g3_<row>_<arm>_s42`
      (reruns), `fm_g3_<row>_w<w>_<arm>_s42` / `fm_areatr_w<w>_<arm>_s42` (bracket). Bracket weights: fss 1 / 0.31,
      areatr 9.3 / 2.8. -> verify: startup lines (`REWARD_VAL_BATCHES: 100` in the queue's fine-tune line, sigma_r from
      config, grid truncated for areatr), then activity vs control and panels before reading any tail column.
      *Status 2026-11-27 (cut arm):* pixel_cut aborted at epoch 8 on peak ratio 1.228 > 1.173 (20 val batches, started
      before the change); pixeltw_cut **trained to NaN from step ~45 and was evaluated as finished** (INVALID: `INVALID.txt`
      in `v4adv_val{ext,sub}/fm_g3_pixeltw_cut_s42`, done line marked); fss_cut aborted at epoch 1, peak ratio 1.28;
      spectralhann_cut healthy (anisotropy 1.32-1.43, peak 0.85-0.97 through epoch 6). Causes and fixes:
      - *NaN:* pixel_tw weights each level by 1/P(Y >= u) on the training list; the G3 configs did not truncate the
        grid, so on the cut list the levels above 50.1 got P = 0 and weight inf (`top weight inf` in the log), and
        NaN > bound is False, so no guard tripped. Fix: `guard_trips` in `src/trainers/reward_finetune.py` stops on a
        non-finite anisotropy, peak ratio or val_reward, logged with the ABORT prefix the queues grep for
        (`tests/test_reward_guard.py`: fails before, passes after; `test_reward_form.py` still passes).
      - *Grid:* pixel_tw and fss now run truncated below 50.1, as the U-Net rows and §48 (rows `pixeltwtr`, `fsstr`).
        Parity on node40 (`logs/fm_g3tr/`, full list, 4 batches): pixeltwtr **30** (same as untruncated: the levels
        above 50.1 add no gradient in 4 batches), fsstr **2.7** (was 3.1). 3-step cut-arm smokes: 13 levels to 31.7,
        pixel_tw top weight 3.5e5 on the cut list (finite), no NaN, guards inside the bounds.
      - *pixel_cut peak abort is 20-batch noise too:* `guard_noise.py` (now also logs the peak guard) on its epoch-8
        checkpoint, seeds 42-47: peak 0.98-1.08 at 100 batches (mean 1.01; 1.05-1.13 at 20), clean cut FM 0.89-0.96
        (mean 0.91; seed 42 reproduces the logged baseline 0.902): a real shift of ~+11%, well below 1.173.
        (`logs/guard_noise/{aborted_pixel_cut_s42,clean_cut}.json`.) So the rule is now: **any abort decided with 20 val batches is
        rerun at parity with 100 first** (this includes areatr, both arms); an abort at 100 batches goes to the bracket.
      Queue revised and relaunched 2026-11-27 11:23 (same file and logs; it was only waiting). Main table: tw-pixel ES
      and FSS rows now read `fm_g3_pixeltwtr@s42` and `fm_g3_fsstr@s42`.
      *2026-11-27 12:30: units shared with node40 (researcher: FM bracket units on node40 too).* The queue now works in
      units (ctl:full, row:arm) claimed by an atomic mkdir in `logs/fm_bracket/claims/` before the first fine-tune;
      node32 (waits for FM_TRUNC_QUEUE_DONE, log `queue.log`) goes front to back, node40 GPUs 2 and 3
      (`NODE40_GPU=2|3 BRACKET_REVERSE=1`, logs `queue_node40_gpu{2,3}.log`, CPUs 0-5, nice 10) start at once and go back
      to front. Dry run with three concurrent instances: no unit ran twice. FM on a node40 V100 runs ~28-30 s per step
      (node32: 7.7), so a completed fine-tune takes ~2.5 days there with its evals; aborts are cheap. Started: GPU 2
      `areatr_cut_s42_rerun` (w 28, 100 val batches; baseline 1.251 / 0.902 as on node32), GPU 3 `fsstr_cut_s42`
      (w 2.7, 13 levels to 31.7). Both with config sigma_r 0.01215.
      *Status 2026-12-01 11:00* (fm-r4 `logs/fm_bracket/{queue*.log,done.txt}`; evals in radar-day-exclusion
      `v4adv_val{ext,sub}_tab`). node40 GPU 0 joined 11-30 13:03 (`queue_node40_gpu0.log`).
      - **Gamed at all weights:** `areatr_cut_s42` (peak ratio 1.257 / 1.321 / 1.179 at w 28 / 9.3 / 2.8, bound 1.172)
        and `fsstr_cut_s42` (1.269 / 1.603 / 1.340 at w 2.7 / 0.9 / 0.27). Full arm going the same way: fsstr 1.355 /
        1.654 at w 2.7 / 0.9, areatr 1.165 / 1.195 at w 28 / 9.3 (bound 1.150); the w/10 runs are running (GPU 2
        fsstr w 0.27 since 12-01 08:05, GPU 3 areatr w 2.8 since 08:53). Researcher 2026-12-01: these rows go in the
        table marked as gaming the reward at every weight (which checkpoint to evaluate is open).
      - **Finished and evaluated:** `ctl_full_s44` (retrain, 10 epochs; INVALID 1-epoch run replaced),
        `pixel_cut_s42_rerun`, `pixel_full_s42_rerun`, `pixeltwtr_cut_s42`. Running: `pixeltwtr_full_s42` (node32,
        since 12-01 03:04), `spectralhann_full_s42_rerun` (node40 GPU 0, since 11-30 13:03).
      - **Pixel energy was inactive:** its val reward stays at 0.0015 in all 10 epochs in both arms. valext exc 0.229
        (full) is inside the control's seed range (0.208-0.285); cut 0.173 is just above it (0.125-0.133).
      - **pixeltwtr_cut_s42 (one seed) is a real rival to Minkowski-truncated:** valext exc 0.380, hit 0.321, FAR
        0.363, FSS 0.503, twCRPS 16.28, CRPS 0.158 (best of the table), against minktr cut s42-44 exc 0.260-0.338,
        FAR 0.432-0.447, FSS 0.433-0.482, twCRPS 16.35-16.48, CRPS 0.161-0.163; but member MAE 0.271 (+8% over the
        control, minktr +3%). valsub mixed: exc 0.286 vs 0.203-0.267, FAR 0.522 vs 0.625-0.653, twCRPS 20.46 vs
        20.00-20.43 (minktr better). Guards fine (anisotropy 1.34). Look at its panels before citing it; seeds
        43 / 44 are the next step if it holds (G3 rule: seeds for a rival outside the seed spread).
      - *Energy or weights?* `pixel` and `pixel_tw` are the same fair pixel energy score (CRPS), without and with the
        chaining function v, both at gradient parity: pixel inactive, pixel_tw active, so the weights carry the
        effect (one seed each; untested alternative: pixel's parity weight too small, a ~10x run separates them).
        Literature (opened 2026-12-01): Wessel et al., MWR 2025, arXiv:2407.15900 (EMOS, CRPS vs twCRPS training,
        body-tail trade-off); Hakvoort et al., arXiv:2503.07374 (CNN, tuned weight, extremes up without significant
        bulk loss); Allen, Ginsbourger & Ziegel, arXiv:2202.12732 (twCRPS is a kernel score, weighted energy score;
        outcome weighting is improper; the reference for `pixel_tw`); **Wessel, Schillinger, Kwasniok & Allen,
        arXiv:2506.13687** (closest precedent: a sample-based conditional generative model, CRPS pre-trained then
        fine-tuned with CRPS + gamma twCRPS, indicator weight at ~q0.975, against the same model on CRPS alone,
        100 copies each: +49% tail-miscalibration skill at gamma 5, body-tail trade-off; univariate station wind).
        Checked and not a precedent: arXiv:2610.26486 (twCRPS for evaluation only), FGN 2506.10772, AIFS-CRPS
        2412.15832, Pacchiardi et al. 2112.08217, EnScale 2509.26258 (unweighted CRPS / energy losses). Not opened:
        HRRRCast 2610.36186 loss form, Harris et al. 2204.02028 CRPS ablation. Gap as of 2026-12-01: no spatial
        generative precipitation model trained or fine-tuned with a twCRPS / weighted energy score, and no CRPS vs
        twCRPS ablation inside one; about a dozen searches, forward citations of 2506.13687 not checked.
      *Follow-up queue, node32, launched 2026-12-01 11:28 (researcher: gamed rows in the table at the parity-weight
      checkpoint at abort; schedule the rest).* fm-r4 `scripts/hpc/run_fm_followup_queue.sh` (PID 993994, log
      `logs/fm_followup/queue.log`, done list `logs/fm_followup/done.txt`), waits for the bracket queue (PID 741207,
      `pixeltwtr_full_s42`). Order: (1) evals of the four gamed parity checkpoints (`fm_areatr_{cut,full}_s42`,
      `fm_g3_fsstr_{cut,full}_s42`, `fm_mink_latest.pth` at abort), `GAMED.txt` in each eval dir once the bracket
      done list says GAMED_AT_ALL_WEIGHTS; (2) FM clean + QM per arm: histograms on the U-Net QM subsets (rtx6000
      `logs/node40/qm/fit_{full,cut}.txt`, M = 1), fit, evals `fm_clean_qm_{full,cut}` with `--qm`; (3)
      `pixeltwtr_cut_s43`, `_s44` (w 30, config identical to s42 apart from the name). Checks: `bash -n`, the s43
      config diffed against s42's. Panels for pixeltwtr cut not made yet.
      *node40 GPU 1, launched 11:28:* `logs/node40/after_eta_tab.sh` (PID 1535976 on node40) waits for
      `ROUND_DONE gpu 1` (after eta_oracle), then `tab_evals.py 0 1` through `node40_run.sh` (eta rows incl.
      `eta_oracle_s42_cut`, `UNet_Ana_20261130_223431`, into `_tab`).
- [ ] **Main table on validation (DECISIONS §47, 2026-11-23).** Scores: FM member averages, q50/q90 patch-maximum
      ratios for RL, FAR, twCRPS per observed tail pixel + CRPS. Re-evals of every table row (U-Net: MSE s42-44, MSE+QM,
      wMSE, quantile, FSS, spectral Hann 0.051, area, Minkowski s42-44, random drop; FM: clean, control and Minkowski
      s42-44) into `radar-day-exclusion/eval_results/extremes/v4adv_val{ext,sub}_tab`, launched 22:14 on node40 GPUs 0-3
      (`logs/tab/tab_evals.py`, 4 cost-balanced shards, logs `logs/node40/tab?_20261123_2214*.log` in fm-r4). Rerun the
      shards after the s44 cut runs finish (skips what exists). Table: `scripts/analysis/main_table.py --out
      radar-day-exclusion/eval_results/tables`. G3 rows fill in from `v4adv_val{ext,sub}/fm_g3_*` as the queue evaluates.
      **The old cut-arm FM summaries in `v4adv_val{ext,sub}` used the full sigma_r (+4.3% residual); superseded.**
      **First build 2026-11-24** (74/74 evals ok; FM s44 cut not trained yet, so FM control and FM + Minkowski are
      2/3 seeds; G3 rows empty). `main_table_val.md`, `main_table_val_interaction.csv`. Readings (validation only):
      - U-Net, H3: Minkowski keeps its tail when the extremes are cut (Exc 0.139 -> 0.132; MSE 0.026 -> 0.013),
        interaction ΔExc +119% [+68, +inf], 3 seeds. Area only does the same (+146% [+73, +inf], 1 seed), so this
        is the area functional's effect, not the full Minkowski set. Peak and q90 interactions include 0.
        The upper bounds are +inf because MSE cut predicts no exceedances in >2.5% of day resamples. **Revised
        (DECISIONS §49): baseline MSE + QM.** ΔExc Minkowski +22% [+9, +47], area-only +37% [+7, +84], FSS 0%
        [-13, +22]; Δq90 area +22% [+2, +47], FSS +22% [+1, +49], Minkowski +19% [0, +48]; ΔPeak only FSS (+11%).
      - FM, H3 reversed: FM + Minkowski loses more than the control from R1 to R4 on every tail column
        (ΔExc -23% [-33, -1], ΔPeak -9% [-12, -7], Δq90 -18% [-22, -15]), though it stays above the control in R4
        (Exc 0.222 vs 0.130). Its R1 gain is the larger one (0.549 vs 0.247) at FAR 0.49 vs 0.25 and +4.9% MAE.
      - twCRPS separates almost nothing among FM rows (16.4-16.7) and is worst for MSE + QM (28.4) and spectral:
        it penalises false tail mass, which the exceedance columns reward.
      - **Anisotropy of the Minkowski U-Net is 0.50-0.55 on all three seeds** (MSE 2.0, FSS 1.18): more power on
        the diagonals than on the axes at high wavenumber. This is not the grid-aligned pathology, but it is a
        large departure; look at the sample images before citing its structural rows.
        **Checked 2026-11-24** (`fm-r4/logs/tab/aniso_panels.py`, `logs/tab/aniso_panels/{samples,spectra}.png`;
        s42 full, w_max = 5.2e-5, all three channels): a single-orientation diagonal ripple, wavevector about
        (0.35, -0.35) cycles/px (period ~3 px along x and y, angle ~135 deg), up to 3x the target's power there
        (mean of per-patch normalised spectra), visible in the zooms as faint diagonal dotting on the cores and
        edges. Per-patch anisotropy: target mean 1.85 / median 1.32, MSE 2.72 / 2.23, Minkowski 0.55 / 0.36. The area-only
        run (1.55) does not show it, which suggests (my inference, untested) the perimeter/Euler terms
        reward the texture. The "materially higher than vanilla" check cannot see it: anisotropy must be
        read two-sided against the target (paired log ratio, DECISIONS §37 (b)).
      - **FM energy_qm vs vanilla FM, spectra and images (2026-11-24**, `logs/tab/aniso_panels_fm.py`,
        `logs/tab/aniso_panels_fm/`; full arm s42, 2 members, same noise for every model): no ripple and no
        orientation change. Per-patch anisotropy target 1.85 / 1.32 (mean / median), FM clean 1.51 / 1.27, control
        1.52 / 1.28, energy 1.46 / 1.25 (backbone mu 2.38 / 1.96). All FM models lack high-k power against the
        target uniformly in angle (about -0.3 dex); energy is the closest (about -0.15). In the paired draws the
        structure and positions are the same; energy raises the cores (patch maxima 98 / 67 / 108 / 42 against
        control 69 / 42 / 55 / 27, target 55 / 80 / 123 / 202), and overshoots on the 55 mm/h patch, consistent with
        FAR 0.49 vs 0.25. No FM model reproduces the target's isolated convective cells (#515).
- [ ] **FM reward truncated below 50.1 (DECISIONS §48, launched 2026-11-24 11:29 on node32, PID 602140).**
      `fm-r4/scripts/hpc/run_fm_trunc_queue.sh`, log `logs/fm_trunc/queue.log`, done list `logs/fm_trunc/done.txt`.
      Waits for the R4 queue (its `mink_cut_s44` is DROPPED), then parity + smoke (check: `reward grid: 13
      thresholds 0.1..31.7 (MINKOWSKI_MAX_THRESHOLD=50.1)` in the smoke logs, and the full-grid parity near 1.0),
      minktr s42 full/cut, areatr s42 full/cut, the G3 queue (area rows DROPPED), minktr s43/s44. ~16 fine-tunes at
      ~12 h plus evals: about 9-10 days. Then add rows `fm_minktr_*` and `fm_areatr_*` to `main_table.py`.
      *Parity + smoke done 2026-11-24 12:29:* weights minkfull 1.3 (known answer: 1.29 in the energy-weight decision,
      which was rounded down to 1.0), **minktr 1.1** (reward share 65%), **areatr 28** (share 4.4%; G3's full-grid area
      weight was 30). Both smoke runs log `reward grid: 13 thresholds 0.1..31.7 (MINKOWSKI_MAX_THRESHOLD=50.1)` and the
      config sigma_r. Note for the ablation: the full-grid FM + Minkowski rows ran at 0.78x their parity weight, the
      truncated ones at 1.0x. minktr_full_s42 started 12:29.
      *Done 2026-11-29 23:32 (FM_TRUNC_QUEUE_DONE): minktr s42-44, both arms, all evaluated.* Seed means [min, max],
      member averages, against the control s42-44 (s44 full = the 11-30 retrain):
      | valext | MAE | exc. ratio | hit | FAR | FSS@50.1 | twCRPS |
      | ctl cut | 0.250 | 0.129 [0.125, 0.133] | 0.114 | 0.156 | 0.321 | 16.74 |
      | minktr cut | 0.258 | 0.304 [0.260, 0.338] | 0.319 | 0.440 | 0.460 | 16.41 |
      | ctl full | 0.250 | 0.242 [0.208, 0.285] | 0.238 | 0.250 | 0.420 | 16.48 |
      | minktr full | 0.260 | 0.479 [0.451, 0.531] | 0.466 | 0.468 | 0.510 | 16.29 |
      valsub the same way: exc cut 0.055 -> 0.233, full 0.236 -> 0.498; FAR cut 0.34 -> 0.63, full 0.37 -> 0.64;
      twCRPS cut 20.68 -> 20.22, full 19.67 -> 19.26. **No seed overlap on any tail column, either arm, either
      subset**, at +3.4% MAE. FAR roughly triples on the cut arm, so part of the gain is predicting exceedances more
      often, but twCRPS (proper, penalises false tail mass) improves on every seed, about 2%. Validation only.
- [x] **H2 test on the stored functionals (DECISIONS §50, 2026-11-24).** `eval_results/tables/h2_functionals_val.md`.
      Inconclusive by the pre-stated rule: Minkowski vs area only at 50.1 mm, cut arm, Euler -8.9% [-13.4, -4.4],
      perimeter -3.0% [-7.1, +1.1]. wMSE's gain stops at the edge of its training data (0% at 50.1, cut arm); the
      other tail-producing losses keep ~20% at 50.1. The perimeter residual is mostly a mass error (low power).
- [ ] FM + QM (eval only), both arms.
- [ ] Seeds 43/44 for control and Minkowski (from E3 step 5) stay; add seeds for any rival within the seed spread.
- [ ] **FM s44 full arm: both runs are 1-epoch models (found 2026-11-25).** `ctl_full_s44` and `mink_full_s44` were
      stopped by the anisotropy guard after epoch 1 (1.658 / 1.595 > 1.523), but `run_fm_r4_queue.sh` has no ABORT
      check, so it marked them done and evaluated them (as with the area-only rows, E3). The control has w_reward = 0
      and tripped too, so this is the guard, not reward hacking. Cause (from the code): the baseline is one noise draw
      of the clean model on the first 8 val batches (`src/trainers/reward_finetune.py:627`), the patches are fixed
      (no shuffle), so only the seed's noise moves it: 1.172 for s44 against 1.601 (s43) and 1.663 (s42), and the
      bound is 1.3x that. *Done 2026-11-25:* s44 removed from both FM rows of `scripts/analysis/main_table.py` (the
      published table never had it: s44 cut was not evaluated yet); lines marked `INVALID_...` in
      `fm-r4/logs/fm_r4/done.txt`; `INVALID.txt` in `fm_{ctl,mink}_s44_full` of `v4adv_val{ext,sub}_tab`.
      To do:
      - [x] Make the guard bound independent of the seed's noise draw. *Done 2026-11-25 (researcher: more
            baseline batches):* `REWARD_GUARD_BATCHES: 100` in `config_v4_adv_fm_energy_qm.yaml` (radar-day-exclusion,
            the base `mkcfg` copies for the trunc and G3 queues, so every fine-tune from the next one on; and main).
            Check (`fm-r4/logs/guard_noise/`, clean full FM, first N val batches, one draw per seed): the script
            reproduces the logged baselines exactly at N = 8 (s42 1.663, s43 1.601, s44 1.172); at N = 100 seeds 42-47
            give 1.423 / 1.460 / 1.478 / 1.461 / 1.485 / 1.356 (at N = 8: 1.17-1.66), so the bound is 1.76-1.93. The two s44 aborts (1.658 / 1.595
            at epoch 1) would have passed. The per-epoch check still uses 20 batches (`REWARD_VAL_BATCHES`); its own
            draw noise (1.1-1.66 on near-clean models) stays below the new bound.
      - [ ] Retrain FM control s44 full (Minkowski s44 is now `minktr` only, since `mink_cut_s44` is DROPPED), or
            drop s44 from FM control; then evaluate `ctl_cut_s44` and rebuild the main table.
            *2026-11-26: retrain queued* as step 1 of `run_fm_bracket_queue.sh` (it moves the INVALID eval dirs aside to
            `fm_ctl_s44_full.INVALID_20261125`, evaluates into `_tab`, and adds the run to `logs/fm_r4/done.txt` for
            `tab_evals.py`). `ctl_cut_s44` eval into `_tab` launched on node40 GPU 3 (`logs/node40/tab_s44_*.log`).
            Then add s44 to the FM control row of `main_table.py` and rebuild.
      - [ ] *Main table rows still to wire (2026-11-26):* `FM + Minkowski (grid < 50.1)` added (`fm_minktr@s42-44`;
            1/3 seeds so far). FM + area only still points at the dropped `fm_g3_area`: switch it to the areatr bracket
            tag the queue picks, and the fss row to its bracket tag. Interim build with s42 minktr (scratch only, not
            written to `eval_results/tables`): ΔExc +7% [-7, +37] against the full-grid row's -23% [-33, -2]; one seed.
      - [ ] Any FM queue must refuse to evaluate a guard-aborted run (the trunc and G3 queues already do).
- [ ] **Skill or recalibration? FM tail diagnostics (added 2026-12-02, researcher: "plan for this").** Readings so far
      (`notes/results_2026-12-03/{significance,perfect_model}.py`, tables in `notes/results_2026-12-03/tables/`;
      valext, u 50.1, day-block B 2000):
      - U-Net: ROC area of "patch peak >= u" from the predicted peak rises +0.06 to +0.07 for area / Minkowski / FSS
        (intervals exclude 0, both arms); MSE + QM unchanged (monotone map: the known answer). Tail CRPS +7% (cut).
      - FM rewards: ROC area unchanged (-0.003 to +0.009, intervals include 0); tail CRPS -1.9% [1.1, 2.7] minktr,
        -2.4% [1.4, 3.4] tw-pixel (cut arm), ~-1% n.s. full. **So the FM gain is mostly recalibration, paid for in
        false alarms** (researcher: note it down).
      - Perfect-model ceiling (member j as truth, mean of the others as forecast): minktr actual 0.835-0.848 vs
        ceiling 0.867-0.875; tw-pixel 0.826-0.856 vs 0.89-0.92; control's 0.93-0.96 is inflated (model event rate
        0.025-0.058 vs observed 0.183). Spread-error ratio of log(1 + patch peak) (1 = calibrated): control 2.3 / 2.9
        (full / cut; 2.9 / 4.2 on events), minktr 1.3 / 1.5, tw-pixel 1.5 / 2.1: overconfident and biased low.
        **Correction (same day): valext is selected on the observation, so its rank and spread-error statistics are
        biased towards "observation too high" even for a calibrated model (forecaster's dilemma); the same holds for
        the conditional exceedance ratio, whose calibrated value is below 1.** On valsub (4,096 random patches;
        `tables/perfect_model_valsub.txt`, `make_rank_hist.py` -> `fig_rank_hist.png`), full / cut:
        extreme-hour frequency (patch peak >= 50.1, model / obs) control 0.47 / 0.17, minktr 1.43 / 0.99, tw-pixel
        1.34 / 0.83; extreme-pixel volume (model / obs, all patches) control 0.29 / 0.07, minktr 0.78 / 0.40,
        tw-pixel 0.74 / 0.46; patch-peak spread-error ratio control 1.29 / 1.37, minktr 0.93 / 0.95, tw-pixel
        0.96 / 1.21; observed peak above all 16 members (calibrated 6%) control 13% / 14%, minktr 5% / 5%, tw-pixel
        5% / 7%. Reading: the rewards fix the frequency and spread of extreme hours (recalibration); the remaining
        gap is core size (pixel volume 0.40-0.46 withheld). Rank-0 spike in every model = drizzle where none was
        observed. Doc section "The rewards work by calibrating the ensemble" and Figure 5.
      *Sampler test launched 2026-12-02 13:57 on node40 GPU 2* (`logs/node40/sampler_steps.py`, log
      `logs/node40/steps_20261202_135730.log`): ctl s42 cut and minktr s42 cut, heun 32 then 64 steps, M = 8,
      valext, into `radar-day-exclusion/eval_results/extremes/v4adv_valext_steps/<lab>_heun{32,64}_m8`; then it
      rejoins the `_ts` re-evals. Startup checked: "(heun, 32 steps, M=8)", sigma_r from config. GPU 2 was taken
      from the `_ts` re-evals: its in-progress job (fm_ctl_s44_cut sub) was stopped and its claim released.
      To do, in order:
      1. Sampler resolution: clean FM (both arms) and minktr s42 with heun-32 and heun-64 against heun-16 on valext,
         new tags (`--steps`). DECISIONS §11 lost 46% of median peak going heun-16 -> euler-8; heun-16 was never
         compared upwards. -> verify: startup line shows the step count; if exceedance / peak rise materially, the
         under-dispersion is partly the sampler, and every FM row needs the converged setting.
      2. In-sample check: control and minktr on a 1,024-patch train subset with extremes (same selection rule as
         valext) -> exceedance / spread-error on train vs val separates underfitting from generalisation.
      3. Peak-location spread vs error: store per member the argmax position (and the observed one) in
         `eval_extremes.py`; calibrated = member-to-obs distance ~ sqrt((M+1)/M) x member-to-member distance.
         Needs a re-eval of the rows in question (FM control, minktr, tw-pixel).
      **Sampler result (2026-12-02 evening, valext, cut arm, s42; M = 8 at 32/64, M = 16 at 16; member-averaged):**

      | model | steps | exc | hit | FAR | FSS@50.1 | twCRPS | median peak ratio |
      |---|---|---|---|---|---|---|---|
      | ctl | 16 | 0.127 | 0.10 | 0.14 | 0.32 | 16.75 | 0.39 |
      | ctl | 32 | 0.191 | 0.18 | 0.26 | 0.38 | 16.62 | 0.46 |
      | ctl | 64 | 0.247 | 0.22 | 0.35 | 0.41 | 16.58 | 0.51 |
      | minktr | 16 | 0.260 | 0.29 | 0.44 | 0.43 | 16.48 | 0.58 |
      | minktr | 32 | 0.287 | 0.31 | 0.48 | 0.43 | 16.45 | 0.60 |
      | minktr | 64 | 0.310 | 0.34 | 0.44 | 0.42 | 16.32 | 0.61 |

      Reading: heun-16 is not converged, and it cuts the control's peaks far more than the rewarded model's.
      The reward's exceedance gain shrinks from 2.0x at 16 steps to 1.25x at a matched 64 steps; twCRPS -1.6%
      and hit +50% remain. Every FM row in the tables uses 16 steps: fair between rows, but it overstates the
      reward against a well-sampled control. Not yet done: ctl full arm, valsub, tw-pixel, a second seed.
      Item 1 above is therefore done for the cut arm only.
      Same evening: FM + QM (`fm_clean_qm_{full,cut}`, QM fitted on each arm's training data) reaches valext
      exceedance 0.905 -> 0.482 with FAR 0.37 -> 0.28 and FSS 0.58 -> 0.56, above both rewards, but its twCRPS
      (17.4 -> 16.7) is no better than the control's. On valsub it gives frequency 1.14 -> 0.53 against 0.99
      for minktr cut. pixeltwtr_cut_s44 aborted at epoch 1 (peak ratio 1.191 > 1.163), so that row has 2 seeds.
      Eta rows on both sets added to `notes/results_2026-12-03/both_sets.py`.
      **Spectral-loss spectra check (queued 2026-12-02 23:40, node32, researcher: "queue this after").** Why the
      spectral loss does not look better on the mm/h spectra: the loss compares |rfft2| of Hann-tapered log1p fields
      (`space=norm`), the plot shows mm/h power. `eval_extremes.py` now also saves `rapsd_loghann_{pred,target}`
      (`loghann_radial_power_spectrum`, tests in `tests/test_loghann_spectrum.py`, commit d4ba53d on fm-r4).
      Queue `logs/spec/spec_evals.sh` (fm-r4; log `logs/spec/spec_evals.log`) on valsub into
      `radar-day-exclusion/eval_results/extremes/v4adv_valsub_spec/`: U-Net spectralhann0.051 / mse / mink s42 and FM
      spectralhann / ctl / minktr s42, both arms; FM with 2 members (spectra use one member, other scores in that
      directory are not table-comparable). Started at once: the node32 `_ts` queue had already finished. NFS check
      after startup: CLOSE 0/s, DELEGRETURN 0/s. Expected about 3 h. -> verify: if the spectral rows sit near 1 in
      log-Hann space and fall away only in mm/h, the loss/metric mismatch explains the plot; if they are low in both,
      the loss is simply weak or gamed. 2-batch smoke (U-Net spectral cut): log-Hann ratio ~0.2 at small scales vs
      0.03-0.07 in mm/h (too few patches to read).
      **Result (2026-12-03 08:10; queue done 00:47; `notes/results_2026-12-03/make_spectra_loghann.py` ->
      `fig_spectra_loghann.png`).** Mean model/observed power, < 8 km | 10-30 km, all data (withheld similar):
      U-Net MSE mm/h 0.04 | 0.09, log-Hann 0.008 | 0.06; U-Net spectral mm/h 0.71 | 0.14, log-Hann 0.33 | 0.25;
      U-Net Minkowski mm/h 0.27 | 0.14, log-Hann 0.28 | 0.09; FM control log-Hann 0.52 | 0.52, FM spectral 0.51 | 0.52,
      FM Minkowski 0.63 | 0.60 (mm/h 0.81 | 0.60). Reading: in its own space the U-Net spectral loss is the best U-Net
      at 10-30 km (2.8x Minkowski), a gain the mm/h plot hides (there it ties with Minkowski), so the space mismatch is
      real; but it reaches only 0.25 even in its own space, and its mm/h ~1 below 6 km is the spike. The FM spectral
      reward equals the control in both spaces: inactive at parity, not a space effect.
      **Overnight results (2026-12-03, in the doc and slides 56-57).** areatr_w2.8_full_s42: 10 epochs, no guard
      abort (peak 1.00, aniso 1.36); valext exc 0.32 / hit 0.30 / FAR 0.35 / FSS 0.45 / twCRPS 16.5 vs control 0.24 /
      0.24 / 0.25 / 0.42 / 16.5 and minktr 0.48 / 0.47 / 0.47 / 0.51 / 16.3. eta_oracle_cut_s42 whole val set: exc
      0.294, hit 0.46, twCRPS 27.1 (xi0.2: 0.195, 0.36, 21.9). Two statistics (`scripts/analysis/two_stats.py`, tables
      in `radar-day-exclusion/eval_results/tables/two_stats_val{ext,sub}.md`): m(50.1, 79) 0.82-1.04 for every row;
      c(50.1) on valsub, cut arm: minktr 0.57, eta xi0.2 0.52, pixeltwtr 0.26, FM + QM 0.24, control 0.06.
      Toy and data checks behind the doc's "mathematical case" section: `toy_double_penalty.py`, `euler_check.py`
      (chi(u) >= 1 exactly when the observed patch max >= u, on all 5,120 val patches, 5-79 mm/h; E[chi] / P(max >= u)
      ~2 at 50-79 mm/h).

**G4. Scorecard v2**
- [ ] Rows: MSE, MSE + QM, wmse, quantile, area-only, windowed spectral, fss, Minkowski | FM clean, FM + QM,
      FM + pixel ES, FM + weighted pixel ES, FM + windowed spectral, FM + fss, FM + area-only, FM + Minkowski
      (energy_qm). SSIM, wet area, optical flow and unwindowed spectral are not reported (G0).
      *Rival comparison figure 2026-12-01* (`scripts/analysis/rival_comparison.py` -> `figures/rival_comparison/
      {unet,fm}_val{ext,sub}.png`): dot plots from the `_tab` summaries, full / cut arm, seed min-max bars; rows with no
      usable eval are drawn as a note (FM area only and FSS: "gamed at every weight"; eta and FM spectral Hann:
      "eval pending"). Rerun it as evals land.
      *First version 2026-11-21 (`scripts/evaluate/r4_scorecard.py`, rows switched to this list; rtx6000 worktree
      `figures/r4_scorecard_v2/val{ext,sub}.{png,md}`).* Pending: FM + QM, the G3 FM rows, FM area-only (bracket).
      fss cut landed 11-21 22:44 (UNet_Ana_20261120_071846): valext exc. ratio 0.338, hit 0.561, FSS 0.551, false
      alarms 9.1% (full 5.6%), anisotropy 0.56; the cut val summary and cut panels were redone with it (11-21 23:18).
      FM summaries on the subsets, MSE + QM | FM clean | control | + Minkowski: `figures/v4adv_val{ext,sub}_fm_{full,cut}/`. MSE + QM landed 11-21 (no MAE column). The FM full control and FM + Minkowski full rows
      were re-evaluated 11-21 with the current `eval_extremes.py` (tags `fm_energy_{ctl,qm}_cond`, valext/valsub,
      `fm_mink_latest.pth`, M = 16, sigma_r from config; the old 11-04 dirs are kept), so no cell is n/a any more.
      Readings, valext / valsub, full list:
      - *FM + Minkowski vs control:* exc. ratio 0.452 / 0.576 vs 0.228 / 0.238, hit 0.481 / 0.553 vs 0.209 / 0.263,
        twCRPS 0.0327 / 0.0082 vs 0.0345 / 0.0085, at equal RMSE and anisotropy (1.36-1.41). But false alarms
        10.0% vs 1.1% on valext (1.2% vs 0.15% on valsub): the reward buys tail by firing on non-event patches too.
        Look at valext non-event samples before claiming the tail gain.
      - *MSE + QM* full: exc. ratio 1.07 on valext (overshoots), false alarms 1.1%, FSS 0.442; on the cut arm the map
        only extrapolates above u (0.82 valext, 0.18 valsub).
      Figures for the G2 rows (2026-11-21, rtx6000 worktree): summaries `figures/v4adv_val_r4_g2_{full,cut}/`
      (val), panels on the six §38 patches
      `figures/v4adv_valext_fields_r4_g2_{full,cut}/` and `figures/v4adv_valext_fields_fm_r4_cut/` (FM member 0,
      full vs cut). What they show:
      - *Windowed spectral 0.51 hacks:* RAPSD up to ~9x the target's power below ~10 km, GPD return levels running to
        ~27,000 mm/h, false alarms 15% (valext); on patch 979 a single-pixel spike of 179 mm/h against a target max
        of 87. Bracket running (G2).
      - *fss* places the cores well on the panels (patch 354: 109 mm/h at the observed core, target 191) and has the
        best FSS, exceedance ratio and hit rate on valext, at RMSE +8% and false alarms 5.6% (valext), the second
        largest after windowed spectral. FSS is its own objective.
      - *wmse* full: anisotropy 2.71 on valext, the highest of the U-Nets; its cut arm loses almost all its tail
        (exc. ratio 0.008).
      - *FM cut vs full:* on the panels the cut-list FM models peak near 50 mm/h (patch 354: 43-51 vs 100-125 for
        full). On valext FM + Minkowski cut keeps exc. ratio 0.297 against 0.132 for the cut control and 0.162 for
        clean cut, with FSS 0.476 vs 0.322 / 0.341; false alarms 3.5% vs 0.5% / 0.8%. One seed; s43/s44 running.

- [ ] **Two statistics no loss enforces (added 2026-11-25; Chang & Sapsis SI §6.3, eqs. 12-13).** Per patch:
      conditional mean m(t) = mean of the pixels >= t, and magnitude-weighted coverage c(t) = sum of the pixels >= t
      over the sum of all pixels. Their distributions (pred vs target) at thresholds above the cut for every table
      row and both arms, from the stored eval arrays (no re-eval if the arrays hold the fields; else add to
      `eval_extremes.py`). -> verify: known answer (prediction = target gives identical distributions).
      *Implemented 2026-12-01 (researcher: "implement the two-statistics eval now").* The stored arrays do not hold
      the fields, so `eval_extremes.py` computes them (`threshold_stats` in `src/evaluation/tail_metrics.py`, commit
      43b4909 in fm-r4 and main): m(t) and c(t) per field and per member at the physical grid plus 125 and 198 mm/h
      (levels at or above the cut: 50.1, 79, 125, 198), arrays `ts_levels`, `ts_cmean_{pred,obs}` ([M,N,K] for the
      prediction), `ts_cover_{pred,obs}`. m(t) is NaN where no pixel reaches t, c(t) NaN for a dry field.
      Checks: `tests/test_threshold_stats.py` (4 known answers incl. prediction = target; fail before with ImportError,
      pass after); smoke on 2 batches (U-Net and FM M = 2): obs arrays identical across models, m_obs(50.1) finite
      exactly where `n_exc_obs` > 0, c monotone in t. Every eval from now on has them (follow-up queue, bracket,
      eta rows). Older rows: `logs/tab/tab_evals.py 0 1 _ts` re-evaluates every valid `_tab` row whose arrays lack
      them into `v4adv_val{ext,sub}_tab_ts` (92 jobs: 21 FM rows, 25 U-Net rows, both subsets; INVALID rows and
      rows not yet tabled skipped; jobs claimed by mkdir in `<out>/.claims`). The `_tab` summaries stay the table;
      `_ts` dirs are only read for the ts arrays. Waiters (launched 2026-12-01 ~12:10): node40 GPUs 0 / 2 / 3 after
      their bracket instance ends, GPU 1 after the eta tab evals (`logs/node40/after_for_ts.sh`, logs
      `after_for_ts_gpu<g>.log`); node32 after the follow-up queue (`logs/tab/after_followup_ts.sh`). Analysis:
      `scripts/analysis/two_stats.py` -> `radar-day-exclusion/eval_results/tables/two_stats_val{ext,sub}.md`, per row
      at 50.1 / 79 / 125 / 198: ratio of medians of m (pred / obs, members pooled, patches where defined) and ratio
      of means of c. Known answer on the smoke arrays: prediction = target gives 1.00 at every level.

**G5. Contingency: an FGN-style CRPS-trained generator (only if time remains or a reviewer asks)**
- [ ] Noise-conditioned residual U-Net on the same backbone, trained with the fair ensemble CRPS per pixel (M = 2-4
      members per step, optionally plus the windowed spectral CRPS); no diffusion. Cost to be measured with a
      10%-data smoke run first (estimate several GPU-days on node32). -> verify: spread-skill ratio ~1 on
      val_subset4096, then the scorecard rows.

**G6. End-of-project option: persistent-homology loss (only if time remains)**
- [ ] `ph` is coded and tested (G1) but costs ~3.7x an MSE step (~7 days per run). Before any run: precompute the
      target diagrams per store row (flips and rotations leave them unchanged) and spread the prediction diagrams
      over node40's 6 cores, then re-time; full and cut, seed 42, parity weight. Until then it is a cost argument in
      the text.

### Validation: every stage passes its checks before the next starts (added 2026-10-19)
`scripts/validate/validate_stage.py <stage>` writes `validation/<stage>/<date>_<commit>.md`
(each check: PASS / FAIL / INFO with numbers) and exits non-zero on any FAIL, so chain scripts
stop on it. A missing artefact is a FAIL, not a skip. Each validator has unit tests that corrupt
a synthetic artefact and confirm the check catches it (`tests/test_validate.py`). Rule: a stage
is signed off by a passing report; its path goes in DECISIONS / EXPERIMENTS when a result is used.
- [x] **store** (2026-10-19): structure vs metadata; sampled rows (NaN, max = metadata, sum <=
      max frame rate, n_wet); coarse / interpolated = coarsen(target); tile-hours recomputed
      from raw through the chain; DEM orientation by geography; scaler; advection-field coverage.
- [x] **gamma** (2026-10-19): thresholds file = config; shapes; sampled rows recomputed;
      invariants (A, P >= 0, A non-increasing and <= patch area, chi integer, zero above the
      patch max, no unwritten rows). Both gate `scripts/hpc/prep_train_v4.sh`.
- [x] **training** (2026-10-19, `scripts/validate/training.py`, `tests/test_validate_training.py`):
      loss thresholds (store `physical_thresholds.npy`, which the loss reads) = config; forward;
      each loss term carries a finite non-zero gradient at w_max (ratio reported); overfit one batch
      (MSE to <= 20%); seeded determinism; checkpoint round trip; warm-up schedule (INFO); run log
      (loss, weight, no NaN). Gates `prep_train_v4.sh` before and after the smoke run.
      *Note:* with MINKOWSKI_WARMUP_EPOCHS = 5 the structural weight is 0 at epoch 0, so a 1-epoch
      smoke run trains on MSE alone; the validator exercises the structural loss directly.
      Still to add for flow matching: the sigma_r startup line (`config FM_RESIDUAL_SCALE=...`).
- [ ] **evaluation**: known answers (prediction = target gives perfect scores; bicubic reproduces
      recorded baselines; GPD recovers a known xi); day-block tests exist (`tests/test_day_block.py`).
- [ ] **splits**: no day / week shared across splits, buffers, events forced into test, inclusion
      weights sum to population counts (partly in `check_datasets.py`).
- [ ] **scan / screening**: v3-equivalence with the new rules off; known-failure catalogue;
      per-rule rates by intensity inside recorded bounds.
- [ ] **raw archive**: frame counts and gaps per day, NaN fractions, timestamp continuity, era.

### Evaluation: uncertainty of the tail tables (added 2026-10-19, DECISIONS §32)
- [x] **Day-block intervals and leave-period-out in `eval_extremes.py`.** *Done 2026-10-19:*
      `--bootstrap B` and `--leave_out 20210616-20210630 @<days file>`, from
      `src/evaluation/day_block.py` (tests: `tests/test_day_block.py`). Output keys
      `dayblock_point`, `dayblock_interval95`, `leave_out` in `extremes_summary.yaml`. v4 run:
      `--pot_threshold 50.1 --bootstrap 200 --leave_out 20210616-20210630
      @<quality_v4/gate_tail/dropped_check/dropped.txt>`. On v4 test, 20 of 486
      days hold 27% of the pixel-hours >= 20.2 mm (June 2021, June 2024, August 2022 outbreaks), so
      tail numbers are driven by a few outbreaks. For every tail statistic (exceedance rates and
      ratio, xi, return levels and RL bias, FSS at the top thresholds), report:
      - the 95% day-block bootstrap interval, resampling processing days and applying the same
        day weights to prediction and observation, so the comparison stays paired;
      - a leave-period-out variant: without 16-30 June 2021, and without the 20 most influential
        days (`quality_v4/gate_tail/summary.md` lists them).
      Model differences smaller than the interval are not claimed.

### Evaluation: generalisation to unseen products and regions (added 2026-10-14)
- [ ] **Cross-dataset test with a product × region ablation (roadmap M6).** Test the
      v4-trained model on Italian radar data. No Italian radar contributes to OPERA
      (DECISIONS §27), so Italy is held out by construction, with no leakage, unlike every
      split of OPERA itself.
      - *Product:* DPC `italian-radar-dpc-srt1-adj` (FBK ArcoDataHub): hourly, 1 km,
        gauge-adjusted, independent network, 2018-07 on (RESEARCH_NOTES §7, FBK notes). Not
        `opera-plus-it-vmi`: reflectivity, 2024 on, and OPERA itself outside Italy.
      - *Preprocessing:* 1 -> 2 km area mean, regridded onto the OPERA grid (it spans Italy; the
        data are NaN there), so DEM lookup (`src.data.geo`), patching and
        `coarsen_and_interpolate` work unchanged. Check DPC's hour convention against ACRR
        (H-45..H) and apply the same scaler. Decide whether our screen runs on DPC (it has its
        own QC): evaluate both "as delivered" and "screened".
      - *Why an ablation:* the Italian test shifts **region** (Apennines, Po valley,
        Mediterranean convection) and **product** (network, processing, gauge adjustment) at
        once, so a skill drop alone cannot be attributed. Two findings make the product side
        large: scales below ~6 km are product-specific (methods draft §6.5), and OPERA reads
        15-20% low at moderate intensities while DPC is gauge-adjusted (§6.6).
      - *Design:*

        | test set | region shift | product shift | role |
        |---|---|---|---|
        | A. OPERA test (v4 splits) | no | no | reference |
        | B. RADKLIM over Germany | no (Germany is trained on) | yes | product effect alone |
        | C. DPC over the Alpine border strip where OPERA also has coverage | no | yes | product effect on the same rain as OPERA |
        | D. DPC over interior Italy | yes | yes | region + product |

        Region effect ~ D against C; product effect ~ B and C against A.
      - *Metric:* skill **relative to a baseline** on the same patches (model vs interpolation
        / the deterministic backbone), not absolute scores, since the baseline suffers the same
        product effects. Report the target's own spectra and Minkowski curves per product, so
        the expected structural mismatch is known before judging the model.
      - *Assumption:* the perfect-model setup (input = coarsened target). With real ERA5
        inputs the test also probes the ERA5 -> radar mapping in a new climate.
      - *Steps:* (1) measure the DPC-OPERA overlap along the Alpine border (open item in
        RESEARCH_NOTES) and how much rain C contains; (2) confirm licence terms for derived
        patches (CC BY-SA) and the hour convention with FBK (franch@fbk.eu); (3) fetch and
        regrid 2018-07 .. 2024; (4) build A-D patch sets; (5) evaluate. B needs only RADKLIM,
        already on disk for the calibration days (more months on request from DWD open data).
      - *Events:* Italian events (N Italy hail 2023-07-19, La Chaux-de-Fonds / Azzano,
        Emilia-Romagna 2023) become testable on DPC even where OPERA has no coverage; ask MCH
        for more (event email to Lionel Moret, 2026-10-14).

### Paper
- [ ] **Write up the hourly weight calibration and bracket (appendix / thesis; researcher, 2026-10-26).**
      Keep every artefact (DECISIONS §37): the gradient audits (`eval_results/gradient_audit/2026-10-21_v4adv_init`,
      `2026-10-22_v4adv_vanilla`), the five bracket runs (`runs/sr_analytical/UNet_Ana_20261021_211732`,
      `_20261022_160540`, `_20261023_121956`, `_20261024_083723`, `_20261025_042024`; do not delete), their
      validation summaries (`eval_results/{backbone,extremes}/v4adv_val/`), `notes/data_analysis_v4/bracket_validation.csv`
      and `bracket_gallery.pdf`. Points to make: the weight transfers by gradient share (1a vs 1b, 2.1x apart);
      on hourly data the loss costs about twice as much MAE as on 15-min; striping grows with the weight and
      the anisotropy cap misses it; every weight thins the long-return-level tail; the bracket was extended
      downward because the winner sat at its edge.
- [ ] **Limitation of the Minkowski loss on a deterministic model (appendix / thesis; researcher, 2026-10-26).**
      Draft: `notes/minkowski_deterministic_limitation.md` (motion invariance / Hadwiger, MSE double penalty,
      grid-estimator anisotropy, fixed stamp, rotation test). Citations still `[CITE?]`. Follow-ups in To explore
      (show the stamp; less anisotropic estimators).
- [ ] **Write up how a loss coupling is checked (appendix / thesis; researcher, 2026-10-26).** The checks that
      tell a working auxiliary loss from an inert or miswired one: the training validator (gradient norms,
      overfit on one batch with both terms falling, determinism, checkpoint round trip; DECISIONS §29 era
      `scripts/validate/`), the gradient / Adam-share audit (`tools/gradient_audit.py`, `notes/gradient_audit.pdf`),
      the activity check (ΔMAE >= +1% vs vanilla), the reward-drop test for the FM coupling
      (`scripts/evaluate/diagnose_coupling.py`, DECISIONS §4), and the image check for gaming.
- [ ] **Rewrite the abstract and contributions for the framing of DECISIONS §51 (2026-11-25).** Lead with the loss
      comparison under withheld extremes; η-learning as the frame (Theorem 4, the area-term W1 identity in the theory
      section); reward fine-tuning as the generative arm. Needs seeds 43/44 for area only and FSS first.
- [ ] **Systematic literature search before claiming any contribution (2026-10-21, researcher).**
      Candidates so far, from a targeted web search only: transferring a validated loss weight
      across datasets by gradient share, and hacking-bounded weight selection for a structural loss
      in precipitation SR (DECISIONS §37). Search plan, sources found and what each covers:
      `notes/weight_selection_literature.md`. Until done, the paper motivates the procedure from the
      established work (GradNorm; Wang, Teng & Perdikaris; Zhong & Maki; Blau & Michaeli; Goodhart
      literature) and claims nothing as new.
- [ ] Add the W₁ identity to the theory section (DECISIONS §13).
- [ ] Report exceedance ratio + RL bias as tail columns. Demote ξ to the text, with the
      confound explained.
- [ ] State the POT-level choice as estimability, not physics.
- [ ] Write up the w=1e-3 hacking episode as a positive result on necessary-not-sufficient.
- [ ] **State that the windowed spectral loss is gamed (researcher, 2026-11-23, DECISIONS §45).** At every weight
      tried the U-Net injects a 1-2 px spike at the patch centre (unwindowed: at the edge), which adds high-wavenumber
      power; the row is reported at w = 0.051 and flagged in every table. Show the panel
      (`figures/spectral_hann_edge_check/`) and the centre-share numbers (§3b). Same theme as the w=1e-3 Minkowski
      episode: a structural objective can be satisfied without the structure.
- [ ] Theory framework (roadmap M5, `RESEARCH_NOTES.md`).
- [ ] **Dataset limitation: coverage rule and coastal bias** (unless fixed first). Only fully
      covered patches are used, which under-represents coastal and network-edge extremes
      (Mediterranean) and drops the Emilia-Romagna events; HyMeX IOP16 is not in the
      archive. Draft text and the three possible improvements (event windows, blind-spot
      repair, masked partial patches) in `notes/events.md` §6.

### Data — quality and size
- [x] **v4 screen and rebuild — started 2026-10-06.** Rules and their reasons: DECISIONS §19;
      readiness gate for training: DECISIONS §20. Writes `quality_v4/`, `OPERA/v4/`,
      `patches_v4/`, `configs/config_v4.yaml`, `configs/quality_v4.yaml`; v3 untouched.
      - *Phase 1, code:* `src/data/radar_screen.py` (repeated value, ceiling table, ceiling
        masking, radar-frame features), `cleaning.boundary_fill(max_size=...)` (default keeps
        v3), v4 hooks in `DayCleaner`, tests; v4-off must reproduce the v3 tables on
        2018-06-15.
      - *Phase 0, calibration* on the known failures (Madrid 2018-04-29, ~10 Valjevo 2023
        ceiling days, r640 c1408 Nov 2019), every day of the 27 events, and 100 random days.
        Gates: every known failure caught; event-tile rejection < 0.5%; gallery of each
        rule's strongest flags looked at. A failed gate stops the build; thresholds are not
        loosened silently.
        *Run 1 (2026-10-06, `logs/phase0_v4.log`):* known failures caught (364.63 and 48.62 in
        the ceiling table, Madrid `estjv` 04-29 00-06 h flagged by rule 3), but the ceiling
        table flagged every level of the coarse value ladders (3,256 rows). Event gate failed,
        all through rule 2: valencia_dana 100%, ce_floods 93%, boris 93%, cannes 35%, andreas
        17% of wet tiles; on random days rejection rose from 0.9% (max 1-10) to 14% (max
        >= 150). Rule 1 rejected 1 event tile. Gate 1 partial: Madrid 96/101 tiles, r640 c1408
        310/408 tile-frames with max >= 31. v4-off regression == v3: passed. Rule 2 now
        compares with the largest count within +-4 dB (DECISIONS §19 status note); run-1
        outputs in `quality_v4/calib/run1/`.
        *Run 2 (2026-10-06, `logs/phase0_v4_run2.log`, `quality_v4/calib/report.md`):* 21
        ceilings (364.63 on 17 radar-years, 48.62 Oradea 2019, and 11.53 = 40.0 dBZ on grthe,
        rsfrg, itbri 2023, not yet explained). Gate 2 passed: worst event 0.14%
        (chauxdefonds, 1 tile, rule 1); random-day rejection <= 0.014% below 150 mm/h, 0.74%
        at >= 150 (Valjevo-area 364.63 tiles). Gate 1: 96/101 Madrid tiles and 310/411 r640
        c1408 tile-frames rejected; the rest are, from the tile columns, outside the failure
        (Madrid after 06 h, when its wet fraction is < 0.2; 48.62 frames with 0-4 ceiling
        pixels, repaired, max_rep <= 2), not yet confirmed by eye. Regression passed.
        *Gallery review (2026-10-07):* the `calib/fig/gallery_*` panels (top 12 by tile max)
        are all 2023 Balkan 364.63 tiles, and their "random / event" panels fall inside that
        failure's window (02-13..08-13), so they are true positives, not false-positive
        candidates; every panel is visibly broken. All 110 tiles with max > 500 are rejected.
        Targeted galleries `calib/fig/madrid_kept.png`, `c4862_kept.png`:
        - *Madrid: closed.* All 96 gate tiles in 00-06 h rejected; the 5 kept are 10:30-13:30,
          max 33-54, scattered convection.
        - *48.62: ceiling handled, a second failure is not.* Kept frames carry 0-4 raw 48.62
          pixels, repaired. Their maxima (138-342 mm/h) are clusters of 2-9 pixels whose 5x5
          median is 0; the repair can copy them (11-18 08:45: 5,524.7 -> 153.4, from an
          equally isolated neighbour).
        - *11.53:* 398 pixels on grthe/rsfrg/itbri; its largest days are all 364.63 failure
          days (weak evidence: the calibration set over-samples them). Repair only; kept
          flagged, still unexplained.
        - *Refused repairs:* 3 rejected tiles look like ordinary frontal bands (max 30-40);
          rate <= 1.4e-4 per bin on random days. What the guard refused is not checked yet.
        *Isolated-maxima count (2026-10-07, `scripts/dataset_v2/isolated_v4.py`,
        `calib/isolated/report.md`, `logs/isolated_v4.log`):* 118,627 tiles with max >= 31,
        v4-cleaned field; isolated = 5x5 median < 0.1 mm/h, window >= 50% covered. Kept tiles
        whose max is isolated: 48.62 days 29-71% (71% at 150-500), random 14-23%, events
        9-16%, in every bin. Strictest cut (11x11 wet fraction < 0.05) at max >= 89: 48.62
        days 15.6%, random 2.7%, events 1.8%, above the 0.5% event gate. **No tile-level
        rule.** The 48.62 days stand out by rate, a radar-day property: candidate feature for
        rule 5 (share of isolated maxima per radar-day), to be decided before Phase 2 because
        it must be computed in the radar pass. The isolated event maxima have not been looked
        at (small real cells or artefacts inside event windows: unknown).
        *By-product: 486.2 mm/h = 66.0 dBZ.* 55 tiles have exactly this max (36 event, 15
        random, 4 Valjevo); no other value in 470-500 is the max of > 3 tiles. Also the v3 max
        of Boris and Valencia DANA. Not in the ceiling table. A product-level cap would make
        the tail censored near 486 rather than truncated at 500; unchecked, read from the
        Phase-2 radar-year histograms.
        *Likely explanation (2026-10-07, while drawing the rule examples):* on data in 0.5 dBZ
        steps the levels are 64.5, 65.0, 65.5, 66.0, 66.5 dBZ = 391.85, 421.09, 452.51,
        486.27, 522.55 mm/h, so 66.0 dBZ is the highest level below our 500 mm/h bound and
        66.5 is repaired: the pile-up follows from quantisation plus the bound (derivable), not
        from a product cap. Seen once directly: 2014-06-08 06:45, r1152 c1024, an artefact arc
        > 500 mm/h whose unconnected leftovers are exactly 486.2, 452.5, 421.1 and 391.8. Which
        of the 55 tiles are artefacts and which are real cores is not checked.
        Rule examples for the MCH deck: `notes/figures/make_rule_examples.py` ->
        `notes/figures/mch/ex_*.png`.
        *Rule 5 + `iso31` (2026-10-07, DECISIONS §19 note):* new radar-pass features `n31`,
        `n_iso31` (`radar_frame_features`, `isolated_mask`), radar-day sums, fourth ranking
        signal (floor 10). Phase-0 check (`logs/phase0_iso.log`, radar pass + frames + rank
        on the 199 days, 21 min; run-2 radar outputs moved to `calib/run2_pre_iso/`): rule-3
        flags (46) and f150 identical to run 2. Oradea Nov 2019: iso31 1,286-8,636 per day vs
        neighbour median 0-3, but score < 0 on 6/7 days, since its own autumn q99 in the
        calibration set (53 days, 7 failing) is 7,525. 761 of 40,435 radar-days score > 0
        (232 event, 407 random), max 0.46; the top-100 review list gets 26 `iso31` rows.
        Reference (q99 / q90 / neighbours only) to be decided on the full-archive ranking.
        Slides on the whole dataset work: `notes/dataset_v4_slides.pdf`.
        **Phase 2 launched 2026-10-07 after this commit** (`logs/radar_pass_v4.log`, ~9 h,
        5,023 day stores).
        *Phase 2 rerun (2026-10-09, DECISIONS §27):* the ownership geometry now uses only the
        radars listed in each composite's `how/nodes` (`scripts/data/opera_nodes.py`, 167 of
        170 months). No Italian, Austrian or Balkan radar is ever listed; CH and HU only from 2014.
        The 2026-10-07 outputs, incl. `review.csv`, are in `quality_v4/phase2_db_geometry/`.
        The rerun runs the radar pass, then ceilings, frames and rank
        (`logs/chain_phase2_contrib.sh`, `logs/radar_pass_v4_contrib.log`, ~9-10 h).
        *Per-rule gallery review (2026-10-07, `scripts/data_quality/rule_gallery.py`,
        `calib/rule_gallery/rule_gallery.pdf`, `index.csv`; logs `logs/rule_gallery_*.log`):*
        prompted by the slide-10 "RLAN ray" example for MCH, which is a front. The census
        re-cleaned a frame sample of the 199 calibration days (9,689 candidate tile-frames;
        tiles with >= 1 px per rule: hot 6,725, spike 4,135, unsupported 628, footprint 141,
        ray 84, ceiling 63, ring 41, refused 14). Per rule, 4 strongest + 8 random flags
        (radar rules: all 20 disk frames, top 12 iso31 radar-days), 144 examples as t-15 |
        t outlined | after the screen | t+15. Provisional verdicts per example (Claude, to be
        overruled by the researcher) in `index.csv`; blank copy `index_blank.csv`.
        Artefact / real rain / mixed / unclear: hot 6/1/2/3, spike 11/1/0/0, footprint
        9/0/3/0, ray 11/2/0/0, ring 9/1/0/2, unsupported 7/2/0/3, ceiling 7/8/0/0 (the 8 are
        1-4 px flags, tile kept), repeated value 11/0/1/0, refused 10/2/0/0, radar-disk
        15/4/0/1, iso31 ranking 10/0/0/2. Rule failures, all hitting real heavy rain:
        - *Ray rule fires on rain bands.* The slide-10 front (2016-05-30 12:30, 112 -> 56
          mm/h inside an event) and a N-S band (2021-11-18, harmless). Worse, the two real
          bands among the refused-repair rejections (Poland derecho 2017-08-12 08:30 r1152
          c896; 2023-06-20 14:15 r384 c512) are the ray mask: 1,098 and 549 px, all refused
          (checked in code), so the guard rejected the whole tile. This answers the run-2
          open point "what the guard refused". True rays are a few px wide, keep their
          azimuth over t+-15 and often run through a site; fronts are wide and move.
          Mechanism read from `cleaning.py:330` (own inference): no width limit in km; the
          axis need only align within 10 deg with *any* radar within 250 km (P ~ 1-(8/9)^N,
          ~50% for N = 6); the line need not reach the site. On most true rays the repair
          lowers the line but leaves it visible.
        - *Hot-pixel repair zeroes rain* (`cleaning.py:115-123`, checked): a hot pixel takes
          the median of its non-hot 5x5 neighbours, falling back to 0 when there are none,
          i.e. inside any hot band > ~4 px wide. 2016-06-05 17:00 r768 c1152 (Elvira event):
          116 wet px up to 83 mm/h set to 0, 115 of them on the hot mask. This is in
          `clean_frame`, so it is in v2/v3 and in the Phase-2 radar pass; its total effect is
          not quantified.
        - *Radar-disk rule flags real storms:* 4/20 flagged frames look like their t+-15
          neighbours, incl. the Mediterranean derecho (itcro 2022-08-18 01:30) and rsbuk
          2017-08-12 / 2023-07-19. For rssam (Valjevo) the owned polygon misses most of the
          failing half-disk; those tiles are rejected by the tile rules instead.
        - *Repeated value rejects a real extreme:* 2023-07-24 19:00 r640 c896 (N-Italy storm),
          51 px of a repeated 4,412 in a core present in all three frames. The ceiling rule
          carries the same risk: real Serbian convection reaches the ceiling value in 1-2 px,
          so >= 5 in a stronger storm would reject it. Repair rather than reject is the
          candidate fix.
        Left untouched by every rule: Valjevo radial streaks (hot #10, 291 mm/h), the roopa
        speckle disk (spike #3-4, iso31 #11-12), parallel rays at 311 mm/h (hot #12). A
        500 mm/h band sits exactly at the footprint bound (ring #12). The slide-10 example in
        `notes/mch_slides.pdf` is still labelled a ray. **Before Phase 3:** fix the ray test
        (km width limit, azimuth fixed over t+-15), the hot-pixel fallback (changes the v3
        reproduction, so needs a decision), and decide repair vs reject for repeated-value and
        ceiling tiles inside events.
        *Persistent artefacts dominate daily accumulations (2026-10-07).* Prompted by MCH's
        suggestion (Nerini) to work with daily aggregates. 16 whole days, v4 chain (`DayCleaner`
        with ceilings and guard): 8 event days (Muenster 2014-07-28, Braunsbach 2016-05-29,
        Poland derecho 2017-08-11, Hodonin 2021-06-24, Bernd 2021-07-14, Med derecho
        2022-08-18, Emilia 2023-05-16, S Germany 2024-06-01) and 8 random ODYSSEY days. Figures
        and scripts: `quality_v4/calib/daily_check/` (`random_daymax.png`,
        `event_daymax_signals.png`).
        - *The daily maximum tile is an artefact on 5/8 random days and >= 6/8 event days*
          (by eye). Random days: stationary flickering spots (2016-11-06, 343 mm), an all-day
          ray plus spokes (2017-02-03, 355 mm), near-radar spokes / anaprop wet in 93/96 frames
          (2017-09-27, 758 mm), a point inside winter rain (2022-02-17), a rectangular block
          (2023-06-18, 325 mm). Event days: radial rays and spokes (Poland, Med derecho,
          Emilia, S Germany), a clutter star around a site (Braunsbach), an isolated 401 mm
          pixel (Bernd). Real: Hodonin, and 3 random-day convective cells.
        - *Mechanism:* these echoes run at 20-80 mm/h, below every v4 trigger (spike, > 500,
          ring >= 89, unsupported), and persist, so temporal support cannot catch them;
          30 mm/h for 20 h is 600 mm. In 15-min fields they are a minor nuisance; summed, they
          set the tail. The random-day q99.9 of daily tile max (500 mm) is theirs, so on this
          sample no event day exceeds it. Raw/cleaned max > 2x: 5% of top-1% tiles at 15 min,
          15% at 1 h, 27% at 24 h: summing amplifies artefacts, it does not dilute them.
        - *Rays inside rain:* in the S Germany and Med derecho peak hours, straight streaks sit
          inside rain at 15 min. The ray rule cannot isolate them, since the >= 1 mm/h
          component is the whole rain area and is not elongated.
        - *Daily alone cannot separate them from real tracks:* the real Hodonin swaths are
          long, straight and narrow too. The 15-min sequence separates them: a cell's peak
          moves, an artefact's peak stays on the same pixel.
        - *Candidate per-pixel-day signals*, at the peak pixel of the 16 daily-max tiles
          (`persist_signals.csv`): S4 = frames in which the pixel is >= 1 mm/h and >= 2x its 5x5
          median ("local-peak persistence"): artefacts 38-74 frames (anaprop 7, but 66
          elsewhere in its tile), real cells 4-12, event-day rays 20-39. S3 = daily total /
          median of a 3-8 px ring: separates points and lines but also fires on real swaths
          (Hodonin, real cells 5-12). S1 (wet fraction) and S2 (relative total variation)
          catch flicker clutter, not steady anaprop. S4 maps light up rays and stars and stay
          dark on real swaths.
        - *Does the v4 filtering improve radar-gauge agreement?* Yes, at every aggregation
          (DE/CH, 1,200-1,500 gauges/day, 63 days: 15 DE/CH event days + 48 random; v4 chain
          incl. tile rejection; `daily_check/gauge_agg.py`). Pearson on log1p, wet pairs,
          raw -> filtered: 15 min 0.63 -> 0.70, 1 h 0.66 -> 0.77, 24 h 0.86 -> 0.89. Radar
          values above 31 mm/h / 20 mm/h / 50 mm/d confirmed by the gauge (gauge >= 20% of
          the radar value): 0.49 -> 0.78, 0.35 -> 0.84, 0.78 -> 0.95. Aggregation alone also
          raises agreement (filtered 0.70 -> 0.77 -> 0.89), but it does not remove the
          amplitude bias in heavy rain: Bernd 2021-07-14, radar daily max 81 mm vs gauge
          162 mm. The persistent-echo class above
          is rare at DE/CH gauges, so this test barely sees it.
          *Recomputed 2026-10-08 on a fixed pair set* (pairs wet in the raw radar, the filtered
          radar or the gauge). The numbers above select pairs on the filtered field, so a
          repaired false echo leaves the sample. Raw -> filtered, with the 95% day-block
          bootstrap interval of the gain:
          - 15 min: 0.628 -> 0.698 (+0.070 [0.041, 0.099]);
          - 1 h: 0.664 -> 0.771 (+0.108 [0.064, 0.145]);
          - 24 h: 0.864 -> 0.887 (+0.022 [0.017, 0.030]).
          Rejection touched < 0.1% of the pairs.
          **Correction (later on 2026-10-08):** the gain is one gauge. DWD 01346 sits on a
          static-clutter pixel (2023), with raw values up to 2.2e5 mm/h.
          - Without it: 15 min 0.699 -> 0.698; 1 h 0.769 -> 0.772; 24 h 0.880 -> 0.887.
          - At DE/CH gauges, filtering barely moves the pooled correlation. The per-rule
            affected-pair test is the informative one (DECISIONS §22).
          Scripts are now
          in the repo: `scripts/data_quality/{gauge_agg,agg_compare,agg_summarize}.py`;
          outputs are in `quality_v4/calib/daily_check/{gout,out}/`.
        Earlier in the day the Muenster/Bernd/Emilia daily maxima (370-400 mm) were read as
        real event totals; they are artefacts. The daily geometry statistics of that run are
        contaminated by these artefacts at the top, so they are not quoted.
      - [ ] **Accumulation screen: clean daily (and hourly) fields with the 15-min sequence**
        (plan, 2026-10-07; researcher: "use the information I have at 15 min to clean the
        data at daily aggregation the best I can"). Needed whether or not the project moves
        to daily targets: the same echoes contaminate hourly sums and the 15-min tail.
        - *Principle:* the daily field cannot tell a ray from a track; the sequence can. All
          signals are computed per pixel-day from the v4-cleaned 15-min stack, keyed on
          persistence and geometry (DECISIONS §17 safeguard 1), never on the daily total alone.
        - *Signals:* (P1) local-peak persistence S4; (P2) radar-anchored lines: the ray test
          run on the S4 map, requiring the axis to pass within a few px of a site, which a
          storm track does not; (P3) persistent flicker: wet in >= ~75% of frames with high
          relative total variation (S1, S2); (P4) daily contrast S3 only as a size/shape filter
          (points, 1-3 px lines, blocks), never alone.
        - *Action (to decide):* daily product: replace small flagged components by the ring
          median of the daily total, refuse large ones (v4 guard), and count the pixel as
          missing; 15-min product: optionally repair the pixel in the frames where it is a
          local peak, which would also fix the rays inside rain. Completeness: a pixel-day
          needs >= N valid frames (EURADCLIM: >= 83.3% availability per cell), with v4-rejected
          tile-frames counted as missing.
        - *Main risk:* real stationary rain is persistent too: orographically locked
          enhancement (Alex, Maggia/Valais, Boris), back-building convection (Muenster core,
          Valencia DANA). P1 should spare them because their peak still wanders by several
          pixels and they are wide, but an orographic maximum fixed to a ridge may not. Check
          those cores explicitly before any threshold is set.
        - *Calibration:* on the 199 Phase-0 days, compute P1-P4 maps; per-signal galleries
          (strongest + random, as `rule_gallery.py`) with the 16 tiles above included; flag
          rate per daily-total bin and per event; DE/CH gauges: daily gauge totals under
          flagged vs unflagged pixel-days.
        - *Where:* per-pixel accumulators (sum, wet count, local-peak count, sum |dx|) cost
          little inside the Phase-3 day loop, which already runs `DayCleaner` over every
          frame; store per-day signal maps or flagged components so that thresholds are set
          at split time, as for v4. Decide before Phase 3 starts. Phase 2 is unaffected.
        *Update 2026-10-08: the target is hourly* (DECISIONS §21). The screen now has to serve
        1-h sums. Its design changes accordingly:
        - signals are computed over a long window (the day);
        - repairs are applied per 15-min frame, and the hour is summed after;
        - a fifth signal, P5, the Lagrangian residual, needs motion fields.
        Full review and ordered steps: RESEARCH_NOTES §7.4e and the first item of
        "Highest value" above.
      - *Phase 2, radar pass* over all days on the `clean_frame` output (before repairs, so a
        repair cannot hide a failure): per radar-frame features and per radar-year value
        histograms (~6-8 h). Then ceiling table, radar-frame thresholds, radar-day ranking and
        gallery -> **review list for the researcher** (top 100 radar-days, cut-off stated).
        *Superseded 2026-10-08 (§24): exclusions come from a pre-stated score; `radar_screen_v4.py
        exclude` (§28). The gallery is a diagnostic only.*
      - *Phase 3, tile scan* with the v4 chain (~12 h): clean_frame -> ceiling masking ->
        guarded repair_static -> repair_unsupported -> post-repair repeated-value count; new
        tile columns `n_ceiling`, `max_rep`, `rep_value`, `n_refused`, `radar_fail_frac`,
        `excluded_day`; rejection decided in `make_splits.py`, reported per rule x intensity
        bin x product and per event.
      - *Phase 4, store + gamma + checks* (~20 h).
      - *Phase 5, audit = the DECISIONS §20 gate:* (1) known failures absent; (2) 100 random
        test tiles with max >= 89 looked at, 95% upper bound on the artefact rate <= 5%;
        (3) dropping the 20 most influential non-event days moves no observation-side table
        number outside its day-block bootstrap interval; (4) events survive (< 0.5% rejected
        per event), no rule's rejection rate climbs steeply with intensity, gauge exceedance
        ratio (DE/CH) no worse than v3 (also closes the ring-at-89 re-validation above);
        (5) remaining xi(u) drift explained, with a truncated-GPD fit
        (`pot_threshold.py --version v4`). **Step 3 (retraining) starts only after the gate.**
        *Revised:* criterion 2 is now gauge false alarms and screen-caused misses (§24, numbers
        in §29). Criteria 1, 2 and 4 also run before the build on the calibration and gauge
        days (`gate_prebuild.py`, §29); 3 and 5 need the build.
      - *Decisions so far (2026-10-06):* ceiling tile-frame rejected at >= 5 pixels, 1-4
        repaired like spikes; radar-day exclusions from a reviewed list (*replaced by a
        pre-stated score, §24 / §28*); scope limited to the
        five rules; no cleaning by tail fit (DECISIONS §20).

      Questions for Daniele Nerini and Lionel Moret are in RESEARCH_NOTES §7.4. Every tail
      column changes if u changes, so settle this before the v2 re-evaluation.
      *Done: v4 built 2026-10-21; corrected-target store `patches_v4_adv` validated (DECISIONS §35).*
- [ ] **ODYSSEY vs NIMBUS gap analysis** (`scripts/data_quality/era_gap.py`; outputs in
      `OPERA/quality_v2/era_gap/`).
      - *Why:* OPERA switched production chain on **2024-07-05**. The grid, 2 km resolution,
        projection and 15-min cadence are unchanged, so nothing is resampled. What changed is
        how a frame is made:
        - ODYSSEY: a quality-weighted composite of the scans in a 15-min window (e.g.
          11:50–12:05);
        - NIMBUS: the lowest-elevation PPI at the nominal time;
        - plus a somewhat different radar set.
      - *Paired* (the 101 days 2024-07-05..10-30 that exist in both products, originals kept
        in `raw/OPERA_orig_postswitch/`): frequencies, quantiles, co-located correlation,
        Minkowski curves, spectra, +15 min persistence. First day (2024-08-01):
        - NIMBUS has 40% fewer pixels ≥ 0.1 mm/h but equal ≥ 10 mm/h;
        - its p90 is 3.25 vs 2.45 mm/h;
        - its +15 min correlation is 0.19 vs 0.35, the time-support difference.
      - *Paired result, all 101 days* (2,407 frames, 97,682 wet tiles; ODYSSEY copies capped at
        150 mm/h, so nothing above 89 mm/h is compared). NIMBUS / ODYSSEY:
        - rain area ≥ 0.1 mm/h 0.71, ≥ 1 mm/h 0.99;
        - exceedance ≥ 10 / 31 / 89 mm/h 1.36 / 1.44 / 2.4;
        - wet-pixel p50 / p90 / p99 ≈ 1.4;
        - perimeter at 10–31 mm/h ≈ 1.8, Euler characteristic ≈ 2.4×;
        - spectral power at 128 / 32 / 8 / 4 km 1.25 / 1.42 / 3.1 / 6.2;
        - +15 min correlation 0.41 → 0.26; co-located log-correlation 0.80.

        So NIMBUS fields are more intense and much rougher and more fragmented at small scales:
        a single instantaneous low-elevation scan against a blended 15-min composite.
        **For NIMBUS evaluation this is not a neutral test set.** An ODYSSEY-trained model will
        under-produce NIMBUS small-scale variance by construction, so spectral, perimeter/χ and
        tail metrics carry a product penalty unrelated to extremeness. Report NIMBUS scores
        against a reference that shares the product (e.g. a NIMBUS-trained or NIMBUS-fine-tuned
        model, or the NIMBUS persistence/bicubic baselines), not in absolute terms.
      - *Month-matched:* NIMBUS months as z-scores against the ODYSSEY interannual spread of
        the same calendar month. This runs inside `rebuild_v2.sh`, after the rescan.
      - *Decision (DECISIONS §18):* train/val/test are ODYSSEY only; NIMBUS is a separate
        product-shift test split. Evaluating on NIMBUS later is planned. Mind that temporal
        statistics such as persistence and advection differ between eras by construction.
- [x] **Complete the screen and validate it against independent data — gate before any v2
      training** (started 2026-10-02; RESEARCH_NOTES §7.4b steps 4, 6, 8, 9, 10). Every new
      check is an *audit flag* first; nothing is removed until the gauges say the rule
      separates artefacts from rain. Then one rebuild, together with the event-set fix below.
      - *Temporal support* (`cleaning.temporal_support`): a cell >= 10 mm/h with no echo
        >= 1 mm/h within 30 km at t +- 15 min. Undecidable when a neighbour frame is missing
        or not covered. Threshold choices to revisit with the gauge result: NIMBUS is less
        persistent frame to frame than ODYSSEY (+15 min corr 0.26 vs 0.41).
      - *Range rings*: not thin arcs in single frames (`cleaning.ring_flag` found none in
        7,005 tiles), but circles in the per-year >= 31 mm/h frequency
        (`scripts/data_quality/ring_climatology.py` -> `quality_v2/ring_mask.npz`,
        `ring_list.csv`). Found: Stevns and Sindal (DK) at ~234 km, every year 2013-2017;
        Ikaalinen (178 km) and Vimpeli (49 km), FI, 2012; none after 2017 (the 2017-09-29
        compositing change). The radar database's years are incomplete (Stevns is listed
        from 2017), so rings are searched about every site, current and archive.
      - *Bad radars* (`scripts/data_quality/radar_quality_v2.py`, whole archive, signals
        relative to the 5 nearest radars): from the climatology alone, 8 consistently bad:
        Bollène (FR, clutter, 15/15 years), Teolo (IT, > 500 mm/h), Fljotsdalsheidi (IS),
        Monte Lauro (IT), Andravida (GR), Debeljak (HR), Hudiksvall and Vara (SE).
        **With the flag signals (2026-10-03, `logs/radar_quality_v2_20261003.log`,
        `quality_v2/radars/`): 14 consistently bad.** The 8 above, plus Ängelholm (SE,
        unsupported maxima, 15 years), Stevns and Sindal (DK, unsupported, 10), Karlskrona
        and Hemse (SE, unsupported), and Berlin (DE, ring 2013-15).
        - The first run with flags (2026-10-03 02:43, in `logs/validation.log`) listed 204
          of 246 radars, which is wrong. Three bugs, fixed in the script; the old outputs are
          in `quality_v2/radars_pre20261003_buggy/`:
          - `ring_share` is zero in 73% of radar-years, so its 95th percentile was 0 and
            `>=` flagged 75.5% of them. An outlier must now also be > 0; ring_share
            flags 2.1%.
          - 9 sites have both a current and an archive entry in the radar database with
            overlapping years (Flechtdorf, Essen, Rostock, Neuhaus, Eisberg, Ängelholm,
            Leksand, Maly Javornik, Kojsovska hola). Both counted as active: they split
            the site's pixels, appeared twice per year (Flechtdorf "28 years"), and were
            each other's nearest neighbour in the relative scores. Radars are now keyed by
            ODIM code, with duplicates merged.
          - 16 sites with no ODIM code (e.g. Monte Lauro, Gelemenovo) were dropped by the
            `groupby`. Their flag stats were also lost, because the scan writes `""` both for
            them and for "no radar within 250 km". They are now keyed by location, and flag
            tiles are re-attributed from the argmax with the same ownership map.
        - *Attribution caveat:* the database lists Stevns and Sindal only from 2017, so their
          2013-16 rings (`ring_list.csv`) fall on the nearest radar active then. Ängelholm's
          ring_share is non-zero only 2013-17, so it is probably carrying Stevns's ring.
          Ringed sites need archive years before a per-radar rule can use ring_share.
      - *QIND*: kept as a covariate. Its scale changes with the product: tail-tile mean QIND
        ~0.2-0.28 under ODYSSEY vs 0.80-0.87 under NIMBUS, so any weight must be normalised
        per product. The gauge validation measures whether it separates real from false
        tail pixels (AUC per era).
      - *Flag scan* (`scripts/dataset_v2/scan_flags.py`, `run_flags.sh` ->
        `quality_v2/flags/`): per covered tile with max >= 1 mm/h: argmax position, nearest
        radar, QIND there, unsupported / undecidable cell maxima, frame-level ring,
        climatological ring. ~57 s/day/worker, ~12 h on 6 workers. Launched 2026-10-02.
      - *Independent truth*: 10-min gauges, open: DWD (~1,000 stations) and MeteoSwiss
        SwissMetNet (`rre150z0`) -> `scripts/validation/fetch_gauges.py` ->
        `OPERA/validation/gauges/`. CombiPrecip and POH/MESHS are open for the last 14 days
        only: the 2012-2026 record has to come from MCH (asked). Lightning: no open
        pan-European source. EURADCLIM needs a KNMI API key.
      - *Gauge sanity check* (`scripts/validation/gauge_qc.py` -> `gauges/gauge_qc.csv`,
        gauges only, never the radar): > 50 mm / 10 min (5 values, incl. 99.9 and 149.6
        mm fault codes), stuck runs of >= 6 identical values >= 1 mm (200), and bursts
        >= 10 mm with exactly 0 before and after AND no rain at any complete gauge within
        30 km over +- 30 min (25 of 78 temporally isolated bursts). 230 of 84.7M wet
        values, 0.2% of values >= 10 mm. `validate_tail.py` masks them.
      - *Validation* (`scripts/validation/gauge_vs_radar.py` -> `validation/pairs/`, then
        `validate_tail.py` -> `validation/validation_summary.md`): radar raw / cleaned /
        flags at every gauge, gauge intervals around t (alignment picked from the lag
        correlation), corroboration rate (gauge >= 1 mm/h) per intensity bin for untouched
        pixels and for each rule's flagged pixels, rain wrongly removed, underestimation,
        QIND AUC per era, untouched-tail corroboration per year.
      - *Validation results (2026-10-03).* **Current outputs: `validation/values_20261003/`**
        (`logs/validate_values_20261003.log`). The first run (`validation/validation_summary.md`,
        `logs/validation.log`) had two bugs, fixed in `validate_tail.py`; see the end of
        this item. Data: 12.1M station-frames, 1,735 gauges (1,454 DWD, 281 SMN), 4,968
        days. The radar frame matches the gauge intervals 10-20 min later in all four
        network × era cells (log-rate correlation 0.29-0.47).
        **Presence** ("corroborated" = gauge ≥ 1 mm/h: it rained, not that the rate is
        right), by raw intensity bin (n):

        | class | [10,31) | [31,89) | [89,150) | [150,500) | ≥500 |
        |---|---|---|---|---|---|
        | untouched | 0.91 (240k) | 0.92 (33k) | 0.91 (2,142) | 0.90 (529) | – (0) |
        | no temporal support | 0.01 (565) | 0.01 (141) | 0.00 (22) | 0.00 (391) | 0.01 (578) |
        | on range ring | 0.82 (606) | 0.50 (90) | 0.00 (19) | 0.00 (783) | 0.00 (980) |
        | spike repaired | 0.13 (1,664) | 0.24 (538) | 0.24 (88) | 0.26 (53) | 0.00 (14) |
        | hot repaired | 0.95 (19) | 1.0 (2) | – | 0.00 (16) | 0.22 (19,193) |
        | tile rejected: unphysical | 0.81 (3,491) | 0.74 (744) | 0.55 (108) | 0.10 (344) | 0.05 (1,589) |
        | tile rejected: ray | 0.73 (298) | 0.57 (35) | 0.25 (8) | 0.00 (21) | 0.06 (33) |

        - *Temporal support* is the cleanest rule: about 1% corroborated in every bin.
        - *Ring*: real rain under the ring below 31 mm/h, none at 89 mm/h and above. This
          supports repairing the pixel over rejecting the tile. Rings and temporal support
          almost never fire under NIMBUS (0 and 2 pixels).
        - *Tile rejection* discards real rain: gauge pixels inside unphysical-rejected
          tiles are 67-79% corroborated below 89 mm/h under ODYSSEY, and 91-97% in every
          bin under NIMBUS. Under NIMBUS a rejected tile is a real storm with one bad
          pixel: mask the pixel instead.
        - *Untouched 150-500 mm/h*: ODYSSEY 0.69 (n=127, median gauge 14 mm/h), NIMBUS
          0.96 (n=402, median 28 mm/h). No untouched v2 pixel exceeds 500 mm/h. Untouched
          tail ≥ 31 by year: 0.77-0.93 for 2013-19, 0.92-0.95 from 2020 (2012: 0.71, n=7).
        - *Hot repair is right*: of 19,193 hot pixels ≥ 500 mm/h, 22% are corroborated
          but only 0.6% have a gauge ≥ 10 mm/h (median 0.06): clutter coinciding with
          drizzle. Presence is a weak test at high rates.
        - *Cleaning removes little rain*: of 19,904 pixels lowered by > 50% from ≥ 31 mm/h,
          the gauge saw ≥ 10 mm/h at 155 (0.8%).
        - *Underestimation*: at gauge ≥ 30 mm/h (117k station-frames), the cleaned 3×3
          radar max is ≥ 10 mm/h in 71.1% of cases, median radar/gauge 0.45.
        - *QIND (raw ≥ 31)*: ODYSSEY AUC 0.26, which is inverted (median QIND 0.20 for
          corroborated vs 0.90 for not); NIMBUS 0.53 (both medians 1.00). It does not
          discriminate, and the ODYSSEY inversion is unexplained. Possibly clutter near a
          radar gets high quality: check before using it even as a covariate.

        **Values** (`validate_tail.py` steps 6-8; `exceedance.csv`, `qq.csv`,
        `conditional.csv`, `rule_values.csv`). The exceedance ratio ρ(u) = N(radar ≥ u) /
        N(gauge ≥ u) is computed over the same station-frames, with no conditioning on
        either side, and is complete for u ≥ 5. Gauge = best single 10-min interval; 90%
        day-block bootstrap. A flat ρ means the tail has the right *shape*. Its level is
        not interpretable: point-vs-2 km and instantaneous-vs-10-min offsets are not
        quantified. ρ, both networks:

        | product | radar | u=10 | 20 | 31 | 53 | 89 | 150 |
        |---|---|---|---|---|---|---|---|
        | ODYSSEY | raw pixel | 0.54 | 0.68 | 0.93 | 2.15 | 11.0 | 204 |
        | ODYSSEY | v2 pixel | 0.50 | 0.51 | 0.51 | 0.52 | 0.82 | 6.5 |
        | ODYSSEY | v2, temporal-support + ring flags excluded | 0.49 | 0.50 | 0.49 | 0.47 | 0.54 | 1.26 |
        | NIMBUS | v2 pixel (flags change nothing) | 0.94 | 1.01 | 1.14 | 1.64 | 3.58 | 31 |
        | | gauge exceedances, ODYSSEY / NIMBUS | 382k / 94k | 111k / 28k | 46k / 12k | 12k / 3.1k | 1,926 / 458 | 101 / 13 |

        - *ODYSSEY*: flat at about 0.5 up to 53 mm/h, so the radar reads about half the
          gauge at every level but the tail shape matches. With the flags applied, it
          stays flat to 89 (0.54). **The POT level u = 31 sits on the calibrated part.**
          At 150 mm/h an excess of about 2.5 remains (1.26 vs 0.5, on 101 gauge
          exceedances).
        - *NIMBUS*: the tail is heavier than the gauges from about 31 mm/h (3.6 at 89), and
          no rule touches it. The pixels are rain (96% corroborated at 150-500) but rated
          higher than the gauges. Single instantaneous scan vs 10-min gauge totals, or hail
          in Z-R? **Test with DWD's open 1-min gauge records.** Until then, tail metrics on
          the `nimbus` split mix the product shift with this excess.
        - *Conditioning both ways*: given a v2 ODYSSEY pixel at 150-500 mm/h, the median
          gauge is 0 (n=652, mostly flagged pixels); under NIMBUS it is 24 mm/h (n=402).
          Given a gauge ≥ 89, the median radar pixel is 31 / 33 mm/h. At the top, the radar
          both misses heavy gauge rain and produces values the gauges don't see, so only
          the unconditioned ρ is read as calibration.
        - *Per rule, by value* (AUC = P(gauge under untouched > gauge under flagged), same
          raw bin; 0.5 = flags rain like any pixel):
          - temporal support 0.84-0.94;
          - ring 0.54 at 10-31 (rain) rising to 0.84 at 150-500;
          - unphysical rejection 0.44-0.50 under NIMBUS (it rejects rain);
          - **spikes 0.82-0.94 under ODYSSEY and 0.90-0.94 under NIMBUS**.
        - **Correction: spike repair is right for NIMBUS too.** The gauge under a repaired
          NIMBUS spike has a median of 0-0.6 mm/h, vs 6-24 under untouched pixels. The
          32-44% presence rate only meant light rain nearby. This replaces the earlier
          reading that the rule is too aggressive for NIMBUS.
        - Figures and write-up: `notes/data_quality_assessment.pdf` Part II (§ "Values: is
          the tail calibrated?"); `notes/figures/make_validation_figures.py`.

        **Two bugs fixed before the current run** (the old outputs are kept in
        `validation/values_20261003_buggy_unscanned_qc/`):
        - *Gauge QC masking on :15 / :45 frames.* `gauge_vs_radar.py` floors t + offset to
          the 10-min grid, so for :15 / :45 frames the gauge columns hold intervals
          labelled 5 min earlier. The mask matched exact offsets, so it missed every flagged
          value on those frames: 267 intervals masked instead of 540, and a
          71 mm / 10 min fault value reached the QQ.
        - *Pairs in tiles v2 never uses.* 4.7% of pairs are in tiles that are not fully
          covered, so they have no row in the tile table, and a missing flag read as "not
          rejected". They counted as v2 / untouched and held values up to ~10⁴ mm/h,
          including the 34 "untouched" pixels ≥ 500 of the first run.
        - Presence numbers moved by ≤ 0.03.
      - *Then decide*, per rule: reject the tile, repair the pixel, weight, or drop the rule;
        and whether the 150-500 mm/h range is kept.
      *Done for v4: the readiness gate (DECISIONS §29, §32).*
- [x] **v3 rebuild: repairs instead of tile rejection, fixed event set — done
      2026-10-05** (`logs/rebuild_v3.log`, 2026-10-04 11:43 -> 10-05 20:28, 33 h on 8 workers:
      scan 12 h, store 13.5 h, gamma 6.7 h). `scripts/dataset_v2/rebuild_v3.sh` ->
      `quality_v3/`, `OPERA/v3/`, `patches_v3/`, `configs/config_v3.yaml` (v2 untouched).
      - *Result:* train 1,962,057 / val 252,809 / test 297,460 / nimbus 487,673 patches;
        `events_test` 36,166 (25 events), `events_nimbus` 5,249 (Boris, Valencia DANA);
        `light_*` / `extremes_*` as in v2. DEM stats mean 296.70, std 410.33 (88 tiles); train
        max 500 mm/h (log1p 6.2166).
      - *Checks* (`check_datasets.py`): `ALL CHECKS PASSED`. Store verify 0 unwritten / max
        mismatches in 402 sampled rows per split; subset == store, DEM, finiteness 60/60 per
        subset; no day shared between any two splits, min gap 2 d.
      - *Open:* the gauge validation below was run with ring repair from 31 mm/h, v3 uses 89.
        Re-run `repair_pairs.py` / `compare_repair.py` at 89 before quoting the numbers.
      - *Cleaning* (`src/data/cleaning.py` `repair_static` / `repair_unsupported`, applied by
        `src/data/day_cleaner.py` in the scan, the store and the validation): footprints
        (regions >= 150 mm/h around a > 500 core), ray components, ring pixels >= 89 mm/h,
        cells without temporal support, each lowered to the median of its outer ring.
        `--no_repair` reproduces the v2 tables exactly (checked on 2018-06-15).
      - *Validated on the same 12.1M gauge pairs* (`repair_pairs.py`, `compare_repair.py`
        -> `validation/repair_v3/repair_comparison.md`):
        - ODYSSEY rho(u) v2 -> v3: 0.52 -> 0.48 at 53, 0.82 -> 0.57 at 89, 6.46 -> 1.47
          [1.12, 1.92] at 150 mm/h (102 gauge exceedances). NIMBUS unchanged (1.15 at 31,
          3.6 at 89): its excess is not an artefact the repairs touch.
        - Repaired pixels: the gauge saw >= 10 mm/h under 5.3% of them (untouched >= 10:
          44.6%). Unsupported cells: gauge q90 0, AUC 0.95. Footprints: gauge q90 <= 0.2,
          AUC 0.90. Rings >= 89: gauge 0.
        - **Weak spot: rings at 31-89 mm/h** (n = 91): gauge >= 10 mm/h under 38.5%, AUC
          0.71. Ring repair from 89 mm/h instead of 31 would keep that rain and still catch
          the ring tail (652 pixels at 150-500, all dry). **Decided 2026-10-04: 89 mm/h**
          (`REPAIR_RING_MIN`); the validation above was run with 31.
        - Regained tiles (v2 rejected, v3 keeps; 9,625 tile-frames at gauges): pixels at
          10-89 mm/h are rain (corroborated 0.74-0.76 vs 0.86-0.88 untouched, AUC
          0.55-0.58); at >= 89 mm/h weaker (0.60 and 0.52, n = 135): some artefact halo
          survives outside the >= 150 footprint.
      - *Events*: 2013 floods and Andreas added, IOP16 unavailable, Emilia-Romagna windows
        (`notes/events.md` §7).
- [ ] **Fix the event set before training on v2** (`notes/events.md` §4–5, 2026-10-02).
      **The first two items are done in v3** (2026-10-05); the tagging, the gallery check and
      options B / C are still open.
      - The May–June 2013 Central European floods and the 27–28 July 2013 "Andreas"
        hailstorms are **training days in v2**: they were never added to
        `configs/prominent_events.yaml` after the 2013 download. Add them, rerun splits →
        store → gamma (~16 h).
      - Three events have no tiles: HyMeX IOP16 is absent from the archive
        (2012-10-10 → 11-08); both Emilia-Romagna episodes have static nodata holes
        (18 and 272 pixels) in their two grid tiles. Recover Emilia-Romagna with shifted
        windows for the event subsets only (option A).
      - Tag events `rate` / `accumulation` and report them separately; check the ten event
        maxima at 450–493 mm/h in the gallery.
      - Next store version: repair static holes (option B), then consider masked partial
        tiles (option C; ≤ 1% NaN adds 15% more ≥ 31 mm/h tiles, ≤ 5% adds 29%).
- [ ] **Talk to Daniele Nerini and Lionel Moret (MCH) about best practices at MeteoSwiss**
      before fixing the screen. Questions prepared in RESEARCH_NOTES §7.4: which
      composite-level filters MCH trusts for OPERA data and with what thresholds, whether MCH
      uses the OPERA QI, how to tell small intense cores from clutter spikes without volume
      data, a defensible plausibility bound for a 15-min 2 km rate, a Swiss reference
      (CombiPrecip) for validating the screened tail, and ML-dataset practice in the
      pysteps / nowcasting community. Added 2026-10-02: how to test o.o.d. capability (options
      O1–O7 and questions, RESEARCH_NOTES §7.4), and whether MCH would validate or co-own a
      released benchmark (§7.4c).
- [ ] **Recompute the DEM-dependent tile features** (`sea_frac`, `dem_mean`,
      `argmax_over_sea`, `wet_over_sea_frac`). They were computed on the mirrored DEM, so the
      `sea_clutter` rule is meaningless on the current feature files; `radar_attribution.py`
      excludes it. Do this as part of extending the audit to the full archive, which needs
      quota headroom (`/work` writes of ~20 MB currently fail).
- [ ] **Read EURADCLIM first** (Overeem et al. 2023, ESSD 15, 1441). KNMI cleaned the *same*
      OPERA 15-min 2 km rain-rate composite (2013–2020) with a Gabella texture filter, a
      static-clutter filter on annual totals (`wradlib.clutter.histo_cut`) and a CLAAS-2
      satellite cloud-type mask (7×7 neighbourhood). It is the closest precedent for our
      screen, and its authors warn that the remaining outliers limit use "especially for use
      in extreme value modeling". Details: RESEARCH_NOTES §7.2.
- [ ] **Check the archive for product breaks.** Independently of the weather, the composite
      changes at: late 2015 (beam-blockage correction and satellite cloud mask introduced),
      **2017-09-29 08:52 UTC** (compositing switches from log (dBZ) to linear (Z) averaging),
      and **2024-07-05** (ODYSSEY → NIMBUS: archive product `QIND_RATE` → `RATE`; confirmed from the archive file names). Radar count also grows
      over time. Compare tail statistics, wet fraction and flag rates across each break
      before pooling years. Restricting to after 2017-09-29 still leaves ~8 years.
- [x] **Finish the archive fetch: 2025-10-23 .. 2026-09-22 still to download.**
      Status as of 2026-09-28, stopped on the user quota (`OSError: [Errno 122] Disk quota
      exceeded`, first on 2026-09-25 21:33 and again on a relaunch on 09-28).

      | | days | size |
      |---|---|---|
      | fetched, 2012-09-04 .. 2025-10-22 | 4,248 | ~1.1 TB |
      | original stores (2023-08-01 .. 2024-10-30, no QIND) | 435 | ~114 GB |
      | **total complete in `raw/OPERA/`** | **4,683** | **1.2 TB** |
      | **left: 2025-10-23 .. 2026-09-22** | **334** | **~46 GB download, ~60-80 GB on disk** |

      Coverage up to 2025-10-22 is complete: 4,683 of the 4,797 calendar days are on disk and
      the other 114 have no data in the archive (the planner's count of days with data
      agrees to within one). Fetched days per year: 2012 46, 2013 338, 2014-2022 every day,
      2023 214, 2024 82 (both mostly covered by the original stores), 2025 281.

      `raw/OPERA/20251023` is a partial store (no `.zmetadata`) from the failed write; the
      resume check rewrites it automatically. The remaining range is all in the `RATE` naming
      era, whose files are larger than the older `QIND_RATE` ones, hence the wide on-disk
      range.

      Before resuming: free space or get the quota raised (`quota` reports nothing on this
      node, so ask the admins for the actual limit), and check headroom with a write larger
      than a few MB — a 50 MB test passed on 09-28 and the fetch still failed 173 MB later.
      Then relaunch (cores 4-5, 2 workers, per CLAUDE.md):

      ```bash
      E=/work/fquareng/.micromamba/envs/dl-stable; R=/home/fquareng/work/data/extremes/OPERA/raw
      LD_LIBRARY_PATH=$E/lib PATH=$E/bin:$PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLOSC_NTHREADS=1 \
      setsid nohup taskset -c 4,5 $E/bin/python -u scripts/data/fetch_opera_archive.py \
          --start 2025-10-23 --end 2026-09-22 --out $R/OPERA --reference $R/OPERA/20230801 \
          --skip_existing --workers 2 > logs/fetch_archive_resume.log 2>&1 &
      ```

      Invoke the env's python directly as above rather than through `micromamba run`: the
      wrapper takes a lock, so parallel launches serialise, and python must run with `-u`
      or the log stays empty behind the output buffer.
      *Done: the archive runs to 2026-09-29.*

- [x] **The 435 original days were capped at 150 mm/h upstream — replaced.**
      *Checked on disk 2026-10-03:* all 457 day stores from 2023-08-01 to 2024-10-30 in
      `raw/OPERA/` are archive stores with QIND. The originals of the 101 post-switch days
      are kept in `raw/OPERA_orig_postswitch/` for the paired era comparison. The automatic
      swap of 09-29 stopped (`logs/refetch_rebuild.log`: 331/435 passed `verify_refetch.py`,
      below the 95% gate). How the remaining days were swapped is not recorded here. The
      v2 build (10-01/02) ran on the replaced stores.
      All 435 original stores (2023-08-01 .. 2024-10-30, no QIND) have a maximum ≤ 150 mm/h,
      while every archive-fetched year has 0.4–2.8% of tiles above it. The pipeline that
      produced them had already applied the 150 mm/h declutter step. On 2024-06-01 the
      archive refetch holds 6,418 pixels above 150 mm/h that the original lacks, while agreeing
      100% below 149 mm/h (footprint IoU 0.9999).
      The first v2 build (2026-09-28/29) was therefore inhomogeneous — capped tail on ~10% of
      its days — and was discarded before its gamma targets finished (report kept in
      `logs/dataset_v2_report_capped_20260929.md`).
      `scripts/dataset_v2/refetch_and_rebuild.sh` does the replacement:
      1. refetches the range into staging;
      2. verifies each day against its original (`verify_refetch.py`: complete, QIND,
         ≥ 90% of time steps, footprint IoU ≥ 0.9, ≥ 95% agreement below 149 mm/h);
      3. swaps and deletes only the passing originals, and stops if < 95% pass;
      4. recomputes the climatology, rescans 2023–24 and rebuilds v2.

      Archive files can also contain `inf`; the scan treats a tile with any non-finite pixel
      as not covered. **This also completes the QIND item below.**
- [x] **Add QIND to the original 435 days (2023-08-01 .. 2024-10-30).** Done by the
      replacement above (2026-10-03: QIND in all 457 stores). Original note: those stores in
      `raw/OPERA/` predate the archive fetcher and hold `TOT_PREC` only; every other day has
      `QIND` beside it. The full-archive fetch ran with `--skip_existing`, so it left them
      untouched — deliberately, since they are the source of the current patch set. To fill
      the gap without disturbing them, refetch that range into a separate directory, e.g.
      `fetch_opera_archive.py --start 2023-08-01 --end 2024-10-30 --out raw/OPERA_qind ...`,
      check that its `TOT_PREC` matches the originals, then copy only the `QIND` arrays across
      (and re-consolidate metadata). Pin to cores 4-11 (CLAUDE.md), 2 cores for the fetcher.

- [x] **The splits leak: random at patch level** (measured 2026-09-23,
      `scripts/data_quality/audit_splits.py`). `split_metadata.py` shuffles *patches*, so all
      three splits span 2023-08-01 → 2024-10-30 over the same 79 tile locations. For val and
      test alike, including the tail:

      | test subset | n | train patch at same timestamp | same tile within ±1 h | adjacent tile, same timestamp |
      |---|---|---|---|---|
      | all | 285,383 | 100.0% | 100.0% | 98.2% |
      | patch max ≥ 31 | 25,591 | 100.0% | 100.0% | 99.4% |
      | patch max ≥ 89 | 6,349 | 100.0% | 100.0% | 99.3% |

      So the test set contains the neighbouring 15-minute frames of storms that are in train.
      Every current score is an interpolation score. Any o.o.d. or "unseen extreme" claim
      needs a split that is blocked in time by event, with a buffer (DECISIONS §15).
      *Fixed from v2 on: week-blocked splits with a 1-day buffer; checked on the v4 lists 2026-10-21 (no shared days, gap >= 2 processing days).*
- [ ] **The `quality_map` array in the patch store is empty**: it is allocated by
      `preprocess_data.py` for every split, and it is all zeros. Fill it on the rebuild
      (QIND or the screening mask), or drop it.
### To explore
- [ ] **Fixed-direction Minkowski texture: checks and remedies** (`notes/minkowski_deterministic_limitation.md` §6).
      (1) Average the high-pass texture over many patches to show the stamp. (2) Perimeter estimator with more
      Crofton directions (2:1 lines) and an Euler characteristic mixing 4- and 8-connectivity; one high-weight run
      to test whether the orientation peak weakens.
- [ ] **Faint block edges in the vanilla backbone (low priority; researcher, 2026-10-26).** In
      `notes/data_analysis_v4/bracket_gallery.pdf` the vanilla UNet keeps some hard edges along the 12.5x coarse
      input cells (the 10 x 10 blocks of the input). Check whether it comes from the interpolated input channel
      or the residual design, and whether the striping measure below picks it up.
- [ ] **Striping measure (in progress 2026-10-26, DECISIONS §37).** Per patch, against its own target:
      (a) edge-orientation excess, the share of strong-gradient pixels whose edge lies within ±5° of the grid
      axes (0°, 90°) **and of the diagonals (±45°)**, prediction minus target; (b) paired anisotropy,
      median log(pred / target). Validated on the bracket before use (vanilla and targets clean, 1.8e-4 mild,
      5.4e-4 clear, 1.8e-3 strong); threshold fixed in DECISIONS before it is applied to new runs.
- [ ] **Follow-up: structural weight set by gradient share during training (2026-10-21, kept for
      later by the researcher).** Instead of a fixed weight, set w each step so the structural term
      contributes a fixed share r* of the gradient (r* measured where the fixed weight was validated,
      15-min data at 1e-4). Scale-free across 15-min, hourly and other products, and one rule for the
      competing losses (would answer the unmatched-budget problem of DECISIONS §16). Close to existing
      gradient-balancing methods: GradNorm (Chen et al., ICML 2018), the PINN learning-rate annealing
      of Wang, Teng & Perdikaris (arXiv 2001.04536), and Zhong & Maki (CVPR 2020, arXiv 1908.05997),
      who set an auxiliary weight from a target gradient-norm ratio. A change of method: the earlier
      results would need re-running for comparison.
- [ ] **More ways to detect unphysical extremes (write-up 2026-10-09, no time now).** All are
      magnitude-free, so they do not depend on trusting any product's peak values (DECISIONS
      §25, "RADKLIM as a presence test"). From most to least independent:
      1. *Satellite cloud-top veto for candidate extremes.* Heavy hourly rain needs deep cloud.
         - A pixel-hour >= ~30 mm with no cloud top colder than ~250-260 K within 10 km and
           +-15 min is physically implausible. The permissive threshold spares warm-topped
           orographic and stratiform rain.
         - Data: Meteosat SEVIRI IR 10.8 um, 15 min, Europe-wide, 2004 on, from the EUMETSAT
           Data Store; or the CM SAF CLAAS cloud type / cloud-top temperature. Only
           candidate pixel-hours need fetching. A free account is needed.
         - EURADCLIM applies a clear-sky veto to all rain (MSG cloud type).
         - Validation: veto rate ~0 on RADKLIM-confirmed extremes, including orographic ones;
           high on the RADKLIM-dry residuals.
      2. *Lightning for convective extremes:* MTG Lightning Imager from July 2024 (free;
         covers the NIMBUS era); earlier years only from commercial networks (EUCLID).
      3. *Lagrangian consistency for extremes.* An extreme hour carried by one frame, with no
         precursor or successor along the motion field, is suspect. The motion fields exist
         now (`hourly.motion_lk`). This generalises the 30 km temporal-support box, which
         surrounding storms satisfy on convective days.
      4. *Storm-object plausibility.* Real extreme cores sit in coherent objects with
         typical size-intensity-gradient relations; a tiny object with a huge peak, or a
         flat plateau, is suspect. Exploratory, and the riskiest, since it is keyed on
         intensity structure (§17).
      5. *Presence checks against regional curated products:* RADKLIM (DE), Italian
         `srt1_adj` (2018 on), CombiPrecip (CH, archive on request).
- [ ] **Train and validate on more than one km-scale hourly dataset** (survey RESEARCH_NOTES
      §7.4f, 2026-10-08). Proposal: RADKLIM (DE), COMEPHORE (FR), MRMS v12 (US) and OPERA v4
      (EU), all on a common 2 km grid with one coarsening operator, plus a real-ERA5-input run.
      To decide:
      - which datasets;
      - 2 km or native 1 km;
      - coarsened target or real ERA5 as input.
      RADKLIM first: the fetcher and reader already exist (`scripts/data/fetch_radklim.py`,
      `src/data/radklim.py`).
      **Agreed 2026-10-08 (researcher):** RADKLIM, MRMS v12, COMEPHORE, then CombiPrecip
      (MeteoSwiss archive on request). Banked for now; the researcher will reopen it.
      **OPERA vs RADKLIM over Germany (2026-10-08, `scripts/data_quality/radklim_geometry.py`,
      `calib/radklim_geometry/summary.txt`).** Sample: two 128 x 128 tiles in central Germany,
      >= 98% RADKLIM-valid, 194 days; 1,185 random and 1,784 event tile-hours with max >= 5 mm.
      - *RADKLIM is much smoother than OPERA at 2 km.*
        - unresolved variance of log1p w.r.t. the 25 km mean: 0.37 vs 0.50-0.61;
        - peak ratio: 3.1-3.4 vs 4.7-6.2;
        - perimeter per area at 1-10 mm: 25-35% lower;
        - median Euler characteristic chi at 1 mm: 12 vs 23 (random), 13 vs 23 (event),
          i.e. half as many fragments;
        - at 20-30 mm the products converge.
      - *chi agrees only moderately:* Spearman 0.58-0.67 across tile-hours at 1-10 mm,
        0.23-0.53 at 20-30 mm.
      - *The screen does not change the geometry:* raw and screened OPERA have the same
        perimeter, chi and U. It acts on the extreme tail, not on the structure of the
        body.
      - *The open question for the main-dataset choice:* is OPERA's extra fine structure
        real, or noise (speckle, drizzle fragments)? Proposed objective tests:
        - cross-spectral coherence of OPERA and RADKLIM by wavelength, with each product's
          spectrum;
        - Lagrangian persistence of the sub-25 km residual in each product: noise does not
          survive advection over 15 min, structure does.
      **Signal or noise? (2026-10-08, `scripts/data_quality/signal_noise.py`,
      `calib/signal_noise/summary.txt`, `spectra.png`.)** Sample: 64 x 64 tiles >= 98% valid
      in RADKLIM, 158 days, 10,140 tile-hours. OPERA's extra fine structure is mostly
      beading, i.e. our plain sum of four 15-min snapshots. It is not radar noise, and there
      is no sign that RADKLIM smooths real structure at wavelengths >= 8 km.
      - *Time alignment matters.*
        - Our ACRR hour (about H-55..H+5) and RADKLIM's (H-70..H-10) overlap 45 min.
        - The OPERA hour built from frames H-60..H-15 covers H-70..H-10 exactly. It raises
          the coherence with RADKLIM from 0.44 to 0.70 at 32 km and from 0.29 to 0.54 at
          16 km.
        - Any product comparison needs exactly matched windows.
      - *Coherence (aligned, advection-corrected OPERA vs RADKLIM, log1p):*
        - 0.85 at 128 km; 0.70 at 32 km; 0.59 at 16 km; 0.44 at 10.7 km; 0.27 at 8 km;
          0.12 at 6.4 km; ~0 below 5 km.
        - The products share most of their variance down to ~12 km wavelength (6 px).
          Below ~6 km (3 px) neither corroborates the other.
      - *(b) Beading confirmed.*
        - chi excess of the plain hour over RADKLIM at 2 mm grows with motion: +2 below
          4 km per 15 min, +5 at 8-20 km per 15 min.
        - Advection correction removes it at every speed: -2..+1 vs RADKLIM; at 1 mm the
          median chi is 5 vs 5.
        - OPERA's excess power at 6-16 km (1.2-2.0x RADKLIM) disappears with the
          correction in moving rain.
      - *(a) Not frame noise, at 4-16 km.* The fine band (difference of Gaussians, sigma 1-4
        px) of consecutive 15-min frames correlates 0.58-0.74 after shifting along the
        motion, while the Eulerian correlation falls to ~0 at >= 12 km per 15 min.
      - *(c) No evidence that RADKLIM smooths real structure at >= 8 km.* After alignment and
        correction, OPERA has 0.65-0.78 of RADKLIM's power at every wavelength, consistent
        with OPERA's general underestimation. Below ~6 km, slow-moving OPERA keeps
        1.4-2.4x RADKLIM's power after correction, where the coherence is ~0. Undetermined
        whether that is OPERA noise or compositing, or RADKLIM smoothing.
      - *Caveats.*
        - The advection correction here is crude: one uniform shift per tile, each frame
          extrapolated +-6 min. It over-smooths fast-moving rain (power 0.3-0.5x at 4-6 km;
          perimeter at 20 mm 0.37x RADKLIM). A proper interpolation between frames along a
          dense motion field is needed for the store.
        - RADKLIM is averaged from 1 to 2 km. The sample is central Germany only.
      - *Consequences:*
        - the OPERA hourly target must be advection-corrected (DECISIONS §21 status note);
        - geometry is no reason to prefer OPERA over RADKLIM, whose hourly sums are built
          from 5-min data and avoid beading by construction;
        - structure below ~6 km is product-specific at 2 km, a limit on any km-scale
          geometric validation.
      **The event-day heavy tail** (screened pixel-hours vs RADKLIM within +-2 px and +-1 h):
      - 30-75 mm: mostly real. Confirmed in 59-75% (event) and 50-70% (random); RADKLIM
        displaces or smooths them.
      - >= 75 mm: mostly residual artefacts. Event days: 75-100 mm confirmed 19%, dry in
        RADKLIM 66%; >= 100 mm confirmed 0/36, dry 83%. Random days n = 16, same picture.
      - So the screen still leaves artefacts at the very top: in Germany ~130 pixel-hours
        >= 75 mm on 79 event days. To find their signature before any new rule.
      **Static clutter vs spikes** (100 random days, from the static-clutter-off run): static
      clutter is 5-17% of the tail removal (5.4% at >= 100 mm, 16.9% at >= 10 mm). The
      `clean_frame` group's tail effect is mostly the spike rule, which RADKLIM classes as
      artefact removal (0-1% confirmed vs 27-56% for kept values).
      **Consolidated methods-and-results draft: `notes/opera_hourly_screen.md`** (2026-10-09). Keep
      it in step with DECISIONS §21-§26 when numbers change.
      **2026-10-09, contamination and the burst rule.**
      - *RADKLIM is now used as a presence test only* (dry = < 5 mm within +-2 px / +-1 h;
        DECISIONS §25). By that test the screen's removals are 85-99% dry.
      - *The kept screened tail over Germany was still contaminated:* 31% dry at >= 50 mm,
        68% at >= 75 mm.
      - *The signature was isolated single-frame bursts on convective days* (88% one frame
        > 80% of the hour; 92% isolated).
      - *The new burst rule (DECISIONS §26) passed its pre-stated test* and is enabled
        (`hourly.rules.burst`). Contamination: 9.6 -> 4.5% at >= 30 mm, 31.5 -> 11.7% at
        >= 50, 69 -> 35% at >= 75 mm.
      - *Scripts:* `radklim_presence.py`, `burst_validate.py`; outputs in
        `calib/radklim_presence`, `calib/burst_validate`.
      - *Target decided:* the plain hourly sum, with the advection-corrected field stored
        alongside (`advection_test.py`, `advection_gauges.py`).
      - *Mahalanobis mask:* acceptance test being rerun after a fix to the removal
        definition (`mask_validate.py`).
      **Open: which dataset is the main one.** Decided after the RADKLIM removal test
      (DECISIONS §24 addendum) and an OPERA-vs-RADKLIM comparison over Germany of both the
      tail and the geometry (Minkowski functionals, peak ratio) on matched hours.
- [ ] **Temporal consistency of the downscaled fields** (ties in with another project of the
      researcher; details to add).
      - *Why it's open:* every model downscales each 15-min frame independently, with no
        temporal input. So nothing makes consecutive outputs consistent. For flow matching,
        independent noise per frame should make it worse (flicker in cell position and peak
        intensity).
      - *Data:* consecutive frames exist only where nothing is subsampled. `events_test`
        (and `events_nimbus`) keep every 15-min tile of every event, so they give full
        sequences. For more, add a `sequences` subset: whole test days, every frame, for
        chosen tiles.
      - *Metrics:*
        1. +15 min correlation of the prediction vs the observation, raw and
           motion-compensated, at 2 / 8 / 32 km. The same tool was started for the
           ODYSSEY/NIMBUS persistence check.
        2. Advect prediction(t) by the observed motion to t+15 and compare it with
           prediction(t+15).
        3. Accumulation consistency: the sum of 4 × 15-min predictions vs the observed 1-h
           total, which also connects to the rate-vs-accumulation question for extremes
           (RESEARCH_NOTES §7.4).
        4. Temporal spectra, and time series of the Minkowski functionals: area, perimeter
           and χ should evolve smoothly for a real storm.
        5. Frame-to-frame jitter of the peak location and value.
      - *Reference levels:* observed persistence is product-dependent (paired days: ODYSSEY
        0.41, NIMBUS 0.26 at +15 min), so compare each model with its own product's
        observations.
      - *Possible remedies to test afterwards:* temporally correlated or shared noise across
        frames for FM, conditioning on the previous frame or output, a temporal loss term.
- [ ] **Can regimes be recognised from the low-res input alone?** Compute the Minkowski
      functionals analytically on the coarse input (plus coarse intensity, wet fraction, DEM)
      and test whether they separate precipitation regimes, without using the high-res field
      as input. Score against target-derived regimes (Steiner convective fraction,
      organisation indices, γ of the target) or MeteoSwiss GWT weather types, used as
      evaluation truth only. Watch the 10×10 coarse patch: γ may need a wider coarse context.
- [ ] **If not, from the predicted Minkowski functionals?** Classify on γ of the model's
      prediction, γ(ŷ). It is also available at inference, but circular: the model could move
      a sample into an easier regime, so use a frozen, detached classifier and check against
      target-derived regimes. Plan and interpretation of the three outcomes: RESEARCH_NOTES
      §4 "To explore".
- [ ] **Reading on precipitation systems as seen on radar**: RESEARCH_NOTES §8 (textbooks,
      conceptual models, European climatologies, orographic, rain-field geometry, weather
      types).
- [ ] **Unsupervised segmentation of radar artefacts** (idea 2026-10-07; **banked as a separate
      later project 2026-10-08**, self-contained write-up in
      `notes/future_project_radar_cleaning.md`). Learn a per-pixel
      artefact mask from the raw 15-min archive, with no labels. This is consistent with
      DECISIONS §17, which rules out a labelled set. The aim is to replace or back up the
      hand-written rules (ray, ring, hot, spike, disk), which the 10-07 gallery showed fail on
      real rain bands and storms (§5, v4 "Per-rule gallery review").
      - *Signal to use: time.* The gallery review found that the t±15 frames are what
        separates rain from artefacts. Rain advects and evolves, while artefacts stay fixed to
        the grid or a radar (rays keep their azimuth, clutter its position) or last a single
        frame. So the input should be a short sequence plus static context: distance and
        azimuth to each radar site, the clutter climatology, and the DEM.
      - *Candidate approaches:*
        - (a) A self-supervised predictor of frame t from t±15 (advection-aware). Large
          residuals are candidate artefacts.
        - (b) Decomposition into a moving rain component and a component that is static or
          radar-anchored, e.g. in polar coordinates around each site.
        - (c) Anomaly scores from a generative model of clean-looking fields.
      - *Main risk:* real extremes are anomalous too. Any anomaly-based mask will flag the
        tail we want to keep, which is the same failure the ray and disk rules showed. So
        report the flag rate per intensity bin, and check the masks against independent data
        (gauges, RADKLIM; DECISIONS §22, §24). The 144-example gallery is an illustration
        only, not ground truth.
      - *Scope:* this is a methods project in its own right, possibly a separate paper or a
        contribution to the benchmark release. It should not block the v4 build. The rule
        fixes listed "before Phase 3" still come first.
      - **Future project, supervised or weakly supervised (researcher, 2026-10-08).** A
        segmentation / classification model (CNN, U-Net, or a spatio-temporal 3-D U-Net or
        video transformer over t-k..t+k) that outputs a per-pixel artefact probability for
        OPERA. On the images the task looks well suited to a CNN: the artefacts have
        stereotyped shapes (rays, rings, spokes, speckle disks, rectangular blocks) and
        stereotyped timing. Defensibility (DECISIONS §24) comes from where the labels come
        from: never from eye judgement. Candidate objective sources, combined as noisy weak
        labels:
        1. *Disagreement with a curated product where one exists:* OPERA high and RADKLIM
           (DE), COMEPHORE (FR) or CombiPrecip (CH) low marks an artefact; agreement marks
           rain. This gives dense pixel labels over those countries.
        2. *The rule screen's high-confidence decisions:* values > 500 mm/h, ceiling values,
           radar-disk failures, persistent radar-anchored lines. Used only where independent
           data (step 1) did not contradict the rule.
        3. *Physical vetoes:* a satellite clear-sky mask (EURADCLIM uses MSG cloud type),
           and lightning for convective echoes (MTG-LI from 2024).
        - *Inputs:* the 15-min sequence, distance and azimuth to the radar sites, the clutter
          and ring climatologies, the DEM, QIND.
        - *Generalisation test:* train with labels from countries that have a curated product,
          test on held-out ones. A model that generalises would extend curated-product quality
          to the rest of the OPERA domain. That is the gap the rule screen cannot close by
          design: it is validated only where independent data exist, ~31% of its tail
          removals.
        - *Evaluation:* the same §22 / §24 tests as the rules (affected pixels moved towards
          the reference, flag rate by intensity bin), on held-out countries and years.
        - *Literature (search 2026-10-08, references in RESEARCH_NOTES §7.5).* No paper found
          that does the exact combination: a label-free decomposition of a composite archive,
          with an advection prior for rain and a grid/polar persistence prior for artefacts,
          evaluated only against independent gauge-adjusted products. This is an inference from
          a search, not proof. Prior work to cite and differ from:
          - EURADCLIM, Overeem et al. 2023: same data and gauge evaluation; rule-based; its
            yearly static-clutter mask is a crude persistence prior;
          - Lepetit et al. 2022: U-Net restoration of single radars, weakly supervised by
            gauges;
          - Bøvith 2008: separates clutter from rain by the difference in motion field;
            supervised, single radar;
          - Odyssey QC, Scovell et al. 2013: already applied to the input, so gains are on top
            of it;
          - Bölz et al. 2026, preprint: label-free via synthetic mixing of cluttered and clean
            scans;
          - method: robust PCA (Candès et al. 2011) and DECOLOR (Zhou et al. 2013: low-rank +
            contiguous outliers + motion).
          Cautions:
          - Self-supervised predictors reproduce any structure they can predict
            (structured Noise2Void, Broaddus et al. 2020; seismic, Birnie et al. 2021). A
            next-frame model learns static clutter and rays as signal, so it catches transient
            errors only.
          - Rare-but-real extremes flagged by anomaly detectors: El Hachem et al. 2022 (check
            flagged extremes against independent data before removal), HadISD (Dunn et al.
            2012), Astronomaly (Lochner & Bassett 2021).
        - **Preferred: unsupervised (discussion 2026-10-08).** Separate by structure, not by
          rarity: "artefact = anomaly" removes the tail, because extremes are anomalous too.
          - *Model:* x_t = r_t + a_t.
            - Rain r_t is advection-predictable: r_t ~ r_{t-1} shifted along the motion field,
              plus smooth growth and decay.
            - Artefact a_t is sparse, and persistent in the grid frame or in polar coordinates
              around each radar (clutter, rays, rings, range patterns).
            - Train only to reconstruct x_t; the clean field is r_t.
          - *Add self-supervised next-frame prediction* for the transient class (spikes,
            single-frame failures).
          - *Baseline:* robust PCA (low-rank + sparse) on a day of frames per radar in polar
            coordinates, compared with the persistence rule.
          - *Hard limits, not separable by structure:*
            - stationary real rain (orographic, back-building) when the motion is ~0;
            - calibration and gain errors;
            - value-level errors (ceilings), which stay with the rules.
          - *Use of independent data:* RADKLIM, COMEPHORE and gauges are used only for model
            selection and evaluation, never for training, so training and test stay separate.
            The test: does a label-free model fitted on all of Europe agree with RADKLIM in
            DE and COMEPHORE in FR?
          - *What is left to defend:* the priors, which are a stated physical symmetry.

### Data hygiene
- [x] Rerun bicubic and `FM + Minkowski reward` at u=31 (done in the 09-16 re-eval).
- [ ] Delete duplicate eval dirs (`backbone_mse` = `backbone_vanilla`,
      `backbone_mink_1e-4` = `backbone_minkowski`, `*_v1` duplicates).
- [ ] Multiple seeds: every result above is a single run with no interval.

### Deferred
- [ ] **v4 15-min companion store (very low priority; researcher, 2026-10-22).** Keeps training and
      evaluation on 15-min rates open on the same footing as the hourly target. Design (agreed):
      - **one screened 15-min frame per stored tile-hour**, drawn at random (seeded) among its four
        frames H-45 .. H, taken from the v4 hourly chain's final frames (`HourlyDay.fin`), so every
        row of `patches_v4_adv` gets a 15-min twin with the same tile, hour, split and exclusions;
      - coarse and interpolated inputs recomputed from that frame; gamma targets on the original
        15-min levels (0.1-150 mm/h, `config.yaml` grid); the frame index stored per row;
      - its own POT level re-derived on the store (not u = 31 inherited);
      - cost: a replay of every stored day without advection (~3 min/day/worker; ~3-4 days with 3
        workers beside training), then ~5 h of gamma targets; disk ~ that of `patches_v4_adv`.
      The v2 / v3 stores have 15-min gamma targets but a different screen, splits and no radar
      exclusions, so they are not comparable with v4 (DECISIONS §36, CLAUDE.md data caveats).
- [ ] b0 (persistent homology) confirmatory run at the winning weight
- [ ] Compute proposal: the scale argument rests on DECISIONS §5–6
- [ ] Emulator-based Minkowski loss: lowest priority, see §1

---

### Superseded by v4 (moved here 2026-10-22)

Items written for v2, v3 or the 15-min data, kept for the record. Each starts with why it is closed.

- *Superseded: the hourly POT level u = 50.1 mm was derived on v4 (DECISIONS §32); its re-derivation on the corrected store is open in the v4 block above.*
  - [x] **Re-derive the POT threshold on v2 instead of inheriting u = 31.** 31 is a point of the
        loss grid used "for estimability" (DECISIONS §10), never tested:
        - ξ_obs flips sign between 31 and 53, and the fitted data were capped and artefact-laden;
        - on v2 (uncapped, cleaned, ODYSSEY only): mean-residual-life plot and ξ / modified-σ
          stability over u ≈ 10–150 mm/h, with bootstrap intervals;
        - runs declustering of exceedances in space and time, pixel-level vs event-maxima fits;
        - per region and season (E3), since one fixed level may not suit all of Europe;
        - then fix one level for every table, or justify keeping 31.

        **First pass on v3, 2026-10-06: not settleable yet, the tail is still artefact-driven.**
        `scripts/data_quality/pot_threshold.py` (extract pixels > 10 mm/h, then GPD fits over
        u = 10-150 with a day-block bootstrap, B = 200; weighted by stratum and unweighted;
        pixel-level and tile x storm-run cluster maxima; per latitude band and season). Outputs in
        `OPERA/quality_v3/pot_threshold/` (`report.md`, `fits.csv`, `mrl.csv`, `fig/`); log
        `logs/pot_threshold_v3.log`. Binned weighted MLE checked against `genpareto.fit` on
        synthetic GPD data (4 decimals) and recovers constant xi, sigma* on a pure GPD.
        - *As built, no threshold is stable.* xi falls monotonically in every pooled split:
          train (weighted) +0.55 at 15, +0.47 at 31, +0.36 at 53, +0.17 at 89, -0.12 at 150;
          test (unweighted = what eval computes as `gpd_xi_obs`) +0.54 at 31, +0.14 at 89.
          Cluster maxima agree with the pixel fits from 53 up. The v1 reference values in
          CLAUDE.md (+0.176 at 31, -0.190 at 53) do not apply to v3.
        - *Cause: two radar failures v3's repairs do not catch* (`fig/tail_suspects.png`):
          - a point mass at **364.63 mm/h** (~64 dBZ saturation): 60,145 train / 14,480 val /
            23,520 test pixels, vs a median 5-8 per 0.01 mm/h bin; 99.6% from 2023, one radar
            near 44.2N 19.2E (tiles r512-640, c1280-1408), a speckled saturated sector. It is
            12% of all test pixels > 89 mm/h.
          - **2018-04-29, southern Spain** (38.8N 5.0W, tiles r256-384 c256-384): a whole
            radar disk at a smooth range-dependent 60-340 mm/h; 16% of all train exceedances of
            89 mm/h come from this one day.
          Neither has a > 500 core, a ray or a ring, so `repair_static` / `repair_unsupported`
          leave them alone.
        - *Removing only those tiles* (797 of 1.07M train, 134 test) flattens the curve: train xi
          +0.36, +0.35, +0.34, +0.36, +0.37 at 31, 40, 53, 70, 89; test +0.28 ... +0.22 ...
          +0.24 over 31-89. So the decline was mostly these artefacts, not sub-asymptotic shape.
          These two were found by eye; at u = 89 the top 10 train days still hold 37% of the
          exceedances, so expect more.
        - *Also found:* in test, event tiles (weight 1) vs the rest of the tail stratum (~2.7)
          make the unweighted eval fit event-heavy; removing them moves xi by <= 0.05. Train
          regions and seasons differ (50-55N is the only subset with tight CIs, xi ~ 0.41 flat
          over 15-53; >= 55N is non-monotone, suspect). NIMBUS has 0.5 dBZ-step point masses
          and a different xi(u) curve; keep it out of any pooled fit.
        - *Identified (2026-10-06):* 364.63 mm/h is exactly 64.0 dBZ under Z = 200 R^1.6, a
          reflectivity ceiling of the Valjevo (Serbia) radar area on 80 rain days in 2023. The
          Spanish disk is Torrejón de Velasco (Madrid). Its > 500 cores were "repaired" to
          their ring median, which is the failing radar too: a flat 88.27 mm/h plateau of
          4,865 pixels in one tile. A repeated-value test (>= 50 pixels of one exact value
          >= 31 mm/h per tile, 0.069% of train tail tiles) found a third failure: a 48.62 mm/h
          (= 50.0 dBZ) ceiling, tile r640 c1408, 7 days in Nov 2019
          (`multiplicity_flags_train.csv`, `fig/tail_suspects_4862.png`). Why the v3 rules miss
          them, and five proposed rules: RESEARCH_NOTES §7.4d.
        - *Next:* implement the RESEARCH_NOTES §7.4d rules (repeated value, ceiling table,
          radar-disk failure, repair guard, episodic radar ranking) under DECISIONS §17 (clear
          errors), rebuild, then rerun `pot_threshold.py --stage all` before choosing u. Keep
          the tail-fit audit as a standard post-build check.
- *Superseded: replaced by v4 (DECISIONS §21-§35).*
  - [x] **v2 dataset family: building (launched 2026-09-28).** Pipeline in `scripts/dataset_v2/`,
        tests `tests/test_cleaning.py`. All of 2012 + 2014 → 2025-10 on disk (4,345 days; 2013
        to be re-downloaded and added).
        1. `run_scan.sh`: per-year clutter climatology over every day, then `scan_tiles.py`.
           Every frame is cleaned by `src/data/cleaning.py` (drizzle floor; static-clutter and
           spike *repair*; no zeroing above 150 mm/h), and every fully covered tile is
           described.
        2. `run_build.sh` (waits for 1):
           - `make_splits.py`:
             - leak-free splits by whole ISO weeks, drawn per calendar month, with 1-day
               buffers, so train is ≥ 2 days from val/test;
             - the 26 catalogued events (`configs/prominent_events.yaml`, sourced from ECMWF,
               MeteoSwiss, DWD, ESSL, AEMET and Météo-France studies) are forced into test;
             - rejects tiles that are `unphysical` (> 500 mm/h after repair) or a `ray` (an
               RLAN ray pointing at a radar);
             - stratified sampling to 3M patches, with per-row inclusion weights.
           - `build_store.py`: store, verify, aux.
           - `config_v2.yaml`.
           - gamma targets.
           - `check_datasets.py`.
        - *Outputs:* `OPERA/v2/` (metadata) and `OPERA/patches_v2/` (store).
          - `full_{train,val,test}`;
          - `light_*`: 25%, same strata shares;
          - `extremes_*`: cleaned max ≥ 31 mm/h;
          - `events_test`: every tile of every event, never subsampled.
          Subset files carry a 5th column (store row), which the datasets now accept.
        - *Checked on a 12-day sample before launch:*
          - rejection concentrated in raw > 500 mm/h (80% rejected, the rest repaired);
          - ray rule < 1% in every intensity bin;
          - stored tile max = metadata max (after fixing a 4-significant-digit CSV rounding
            bug);
          - subsets return exactly their store rows;
          - DEM correct;
          - leak checks pass.
        - *Consequence:* the scaler moves from `log1p` 5.02 to ~6.19, because rates are no
          longer zeroed above 150 mm/h.
        - *After it finishes:* review `OPERA/v2/report.md` (rejection by intensity, per-event
          coverage), then verify and delete the old store. Legacy `.npz` dumps in
          `patches/precip/{train,validation,test}/` hold 480 GB and are unused by this repo.
        - *Known limits:*
          - tiles need 100% radar coverage, so a single nodata pixel excludes a tile;
            Emilia-Romagna may get no event tiles because of this;
          - radar rates underestimate intense rain (Valencia: 28.6 mm/h radar pixel vs
            184.6 mm/h gauge-hour at Turís);
          - ring artefacts are not detected yet.
        - *Built 2026-10-01/02* (`logs/dataset_v2_build3.log`, `logs/finish_nimbus_gamma.log`):
          train 1,977,908 / val 251,667 / test 282,684 / nimbus 487,743 patches; 3,168 / 404 /
          463 / 801 days; min gap 2 days. The first gamma run skipped the `nimbus` group
          (`compute_gamma_targets.py` listed only train/validation/test; fixed), so the checks
          were rerun after it: **ALL CHECKS PASSED** (2026-10-02 13:30; every subset of all four splits, DataLoader, no shared days, min gap 2 d). The legacy `.npz` dumps were deleted on 2026-10-01; the old store `patches/precip/preprocessed_dataset.zarr` can go now (approved after verification).
- *Superseded: replaced by the v4 radar-day rule (§28) and the radar-bias tests and exclusions (§36).*
  - [x] **Consistently bad radars** (`scripts/data_quality/radar_attribution.py`, 2026-09-28,
        on the 745 audited days; outputs in `OPERA/quality/radars/`). Pixels and tail peaks are
        attributed to the nearest active OPERA radar (radar database now in `OPERA/meta/`).
        "Consistently bad" = in the worst 10% on the same signal in ≥ 3 of the 4 well-sampled
        years (2012, 2013, 2023, 2024; 2016 and 2020 have only 5–6 audited days). 7 of 260:
        - *static hot clutter* (≥ 31 mm/h in > 1% of steps, ~100× climatology): Bollène (FR,
          S-band) and Montclar (FR), both 4/4 years, plus Abbeville and Cherves (FR);
        - *dirty tail*: Ängelholm (SE; 132 tail tiles > 500 mm/h), Gelemenovo (BG, S-band; 564
          pixels ever > 500 mm/h), Røst (NO).

        Just below the threshold (2 of 4 years), but with the most unphysical tiles: Emden and
        Rostock (DE), De Bilt (NL), Virring and Bornholm (DK), Vara and Karlskrona (SE). So the
        southern Baltic / Øresund / North Sea coast is a hot spot for > 500 mm/h spikes.

        The map also shows, independently of any radar ranking:
        - RLAN rays around Iceland, Iberia, southern France and the Balkans;
        - range rings over southern Scandinavia;
        - a heavily contaminated region over Romania/Bulgaria;
        - a single tile at Weissfluhgipfel (CH) that supplies the three largest maxima of all
          745 days (110,000–123,000 mm/h).

        Caveats: nearest-radar attribution is approximate in dense networks, the ranking is
        relative, and only 745 of ~4,700 days on disk were audited.
- *Superseded: replaced by the v4 screen (§19-§31).*
  - [x] **Artefact screening.** The patch pool contains a substantial number of patches that
        are not precipitation but bad radar observations. They concentrate at the top of the
        intensity distribution, so *any* selection that ranks on patch max draws them
        preferentially — the first field-panel selection picked three artefacts out of three.
        This contaminates the tail the whole project is about: the POT fits, the exceedance
        ratio and the `--n_extreme` figure patches all read from that same top slice.
        Needed: a quality score per patch (candidates — speckle / isolated-pixel fraction,
        implausible spatial gradients, the ring and spoke geometry typical of radar artefacts,
        disagreement with neighbouring time steps) and a screened patch list. Until then, look
        at the images before believing anything driven by the extreme top of the distribution.

        First measurements on the test split (285,383 patches, from `backbone/vanilla` arrays):

        | statistic | u=31 | u=53 | u=89 |
        |---|---|---|---|
        | patches above u | 25,591 (8.97%) | 13,949 (4.89%) | 6,349 (2.23%) |
        | share with `tmean/tmax` < 1e-3 | 25.9% | 27.8% | 29.3% |
        | share with `tmean/tmax` < 1e-2 | 85.8% | 90.1% | 92.6% |
        | median patch mean | 0.183 mm/h | 0.231 mm/h | 0.294 mm/h |

        `tmean/tmax` is a cheap concentration proxy — near zero means the whole patch mass sits
        in a few pixels. The share of such patches **rises** with the threshold, which is
        backwards: a stronger convective cell wets *more* area, not less. Spot checks agree —
        the p97 patch has target max 74.9 mm/h with an input max of 0.4 mm/h over a sea-level
        DEM (sea clutter), and the p95 patch is a single 52 mm/h speck in an otherwise dry
        field. So the contamination is not confined to the extreme top; it reaches well down
        into the POT range at u=31.

- *Superseded: v4 keeps rates as measured and repairs footprints > 500 mm/h and ceiling values (§19, §23).*
  - [x] **Revisit the > 150 mm/h policy of the v2 datasets** (decided 2026-09-28, provisional).
        The v2 rebuild no longer zeroes anything. Values up to 500 mm/h (~67 dBZ with
        Marshall–Palmer, i.e. hail-contaminated cores) are kept as measured, isolated
        unsupported spikes are corrected at pixel level, and tiles still above 500 mm/h after
        that are rejected as artefacts. Settle the bound with MCH (RESEARCH_NOTES §7.4), and
        check how it moves the scaler (`log1p(max)`), the top physical threshold (150) and the
        tail metrics.
- *Superseded: fixed from v2 on: nothing is zeroed above 150 mm/h.*
  - [x] **Everything above 150 mm/h is set to zero, not clipped.** Located:
        `config.yaml: DECLUTTER_THRESHOLD: 150.0` feeding
        `src/data/preprocessing.py::filter_precip_bounds`, whose mask is
        `(arr < drizzle) | (arr > declutter)` followed by `arr[mask] = 0.0`. So a genuine
        200 mm/h cell is not reduced to 150 — it is turned into a **dry pixel**, and the
        surrounding storm keeps its structure with a hole punched in the middle. The observed
        maximum of exactly 150.000 mm/h (15 patches, none above) is the signature of that
        boundary, not of a physical limit: the downloaded OPERA composite records rates
        continuously with no such ceiling, so the truncation is entirely ours.

        This is not a cosmetic issue for a project about extremes. The GPD is fitted on
        exceedances drawn from a tail that has been both censored and holed, so `gpd_xi_obs`
        and every return level derived from it are biased by an unknown amount, and the
        "binding limit is pixel mass" finding was measured on data with its heaviest pixels
        deleted. Decide deliberately whether to clip, to drop the affected patches, or to
        screen on the quality index instead (which is what the threshold was reaching for),
        and re-derive the tail numbers afterwards.
        (Separately, 66,992 patches — 23.5% — are completely dry, `tmax` exactly 0.)
- *Superseded: done: v4 uses the full archive 2012-2026; an o.o.d. hold-out is roadmap M2.*
  - [x] **Enlarge the dataset**, especially for o.o.d. extremes (tab:ood is still deferred
        below, and the current pool is too small to hold out a genuine o.o.d. tail after
        artefact screening removes part of it). The full OPERA archive (2012–) is now openly
        available: the EUMETNET Open Radar Data API is fully operational on MeteoGate and IP
        whitelisting is no longer required. Anonymous access works without credentials at a
        low rate limit; an API key from https://devportal.meteogate.eu/ raises it. Endpoint
        `https://api.meteogate.eu/eu-eumetnet-weather-radar`, OGC EDR format, composites under
        location id `0-20010-0-OPERA`; bulk files sit on S3 at `s3.waw3-1.cloudferro.com`.
        Note the old endpoints stop working after 30 June.

        **Access verified — one file downloaded and inspected end to end.** Two separate
        services, and the useful one needs no credentials at all:

        - *EDR API*, `https://api.meteogate.eu/eu-eumetnet-weather-radar`. Needs the API key
          (`-H "apikey: ..."`), which raises the limit from 200/h anonymous to 2000/h. It only
          covers a **24-hour rolling window** and returns metadata plus S3 links, not data.
          Use it for discovery only.
        - *S3, anonymous, no key and no signing* — this is the bulk path:
          - `openradar-24h`  — rolling 24 h
          - `openradar-archive` — **2012 through 2026, complete**, anonymously listable
          - layout `<bucket>/YYYY/MM/DD/OPERA/COMP/OPERA@YYYYMMDDTHHMM@0@<PRODUCT>.h5`
            (also `.tiff`). Archive products are named `QIND_RATE`, `DBZH_QIND`, `ACRR_QIND`;
            the live bucket uses plain `RATE`.

        `scripts/data/fetch_opera_archive.py` implements this: `--list` reports what the
        archive holds over a date range without downloading, and the default mode downloads
        RATE + QIND, reprojects onto the grid taken from an existing raw zarr day, and writes
        one per-day zarr store in the layout preprocessing already reads. It needs `h5py`,
        which is **not** in `dl-stable` (`micromamba install -n dl-stable -c conda-forge
        h5py`); listing works without it.

        A downloaded composite is ODIM HDF5, grid 2200x1900, projection
        `+proj=laea +lat_0=55 +lon_0=10 +x_0=1950000 +y_0=-2100000 +ellps=WGS84` — the same
        LAEA grid as `europe_dem_laea.tif`, so it drops into the existing preprocessing.
        ~1 MB per 15-minute composite to download. On disk the per-day stores are larger than
        that (float64, two fields): ~236 MB/day measured on 2012, so ~85 GB/year. `/work` has
        ~19 TB free, but **the per-user quota is the binding limit**, not the filesystem — see
        the fetch status entry below.

- *Superseded: a finding, folded into the v4 screen.*
  - [x] **What the raw source actually contains** (measured on the fetched 2018-06-15, 96
        composites). The archive is far dirtier than the patch set suggests, because the
        declutter step hides it: per-timestep maxima exceed 500 mm/h in **52 of 96** steps and
        peak at **13,072 mm/h**, while the worst step has only 14 pixels above 150 mm/h and 1
        above 2000. So the offenders are isolated pixels, i.e. clutter, and `DECLUTTER_THRESHOLD`
        is doing real work — the objection is to *how*, since zeroing them punches holes in
        otherwise good fields instead of rejecting the pixel or the patch. Any rebuild needs an
        explicit outlier policy; there is no threshold-free version of this dataset.

- *Superseded: decided: QIND is a reliability score, not an artefact detector (§17, RESEARCH_NOTES §7.1); not used.*
  - [x] **Use the OPERA quality index for artefact screening — it is already in the files,
        but it is not sufficient on its own.** *What it measures* (RESEARCH_NOTES §7.1): a
        total quality index from IMGW's RADVOL-QC / BALTRAD `qi_total`. It is the product of
        individual indices for technical radar parameters, range, beam height, blockage,
        attenuation and QC detections, and in ODYSSEY it weights each radar's contribution to
        the composite. So it is an a-priori, mostly geometric *reliability* score, **not** a
        detector of non-meteorological echoes, and it is not harmonised across countries. Use
        it as a covariate or soft weight, not as the screen.
        Each composite carries a companion quality field (`pl.imgw.quality.qi_total`, values in
        [0,1]; a separate `QIND` dataset in the archive products). On the test composite it
        separates the way the artefact hypothesis predicts on the 2026 live composite: 21.0% of
        all valid pixels have QI < 0.8, but **41.7%** of pixels at or above 31 mm/h do — extreme
        pixels twice as likely to be flagged. It costs nothing extra to fetch and our current
        patches discard it, having been built from the rate field alone.

        The separation is not uniform, though. On 2018-06-15T16:30 the pixels above 500 mm/h
        had mean QI 0.267 against a field mean of 0.282 — essentially no signal. So treat QI as
        one feature among several rather than the screen itself, and validate it per period
        before relying on it; the quality algorithms behind it have changed over the archive.

- *Superseded: fixed from v2 on: no cap.*
  - [x] **The 150 mm/h cap is ours, not OPERA's.** The downloaded composite has no such
        ceiling (its own max was 81.6 mm/h with values recorded continuously). So the exact
        150.000 cap seen in the patch dataset is imposed somewhere in our preprocessing, which
        means it is ours to remove when the dataset is rebuilt.


- *Superseded: QIND is not used (above).*
  - [x] **QIND in the archive covers only part of the rate field.** On 2012-09-04 it is NaN on
        ~93% of pixels against ~57% for the rate. Measure the coverage per year before
        building a rule on it; the audit summary does this per tile (`q_cov`).
- *Superseded: replaced by the v4 screen and its validation.*
  - [x] **Audit suite in place** (`scripts/data_quality/`, 2026-09-23). A 5-day smoke test
        already shows the any-flag rate rising with raw max (14% at 1–10 mm/h → 69% at 89–150
        → 100% above 150), 2012 much dirtier than 2024, and static-clutter pixels that exceed
        31 mm/h in 35% of time steps. Next: run it on the full archive. **No labelled set**
        (DECISIONS §17). Instead, tune the rules towards clear errors only, report each rule's
        rejection rate per intensity bin, and spot-check each rule's gallery by eye.

- *Superseded: pre-v4 checkpoints (15-min, mirrored DEM) are not comparable with v4 and are retrained.*
  - [x] Attribute the 09-13 → 09-16 shifts in the FM rows (σ_r guard? eval patch?) before
        quoting either version.
- *Superseded: pre-v4 tables; the v4 tables are built afresh on one patch set.*
  - [x] Put FM and deterministic rows on the same patches (the full set for FM, or the 4,096
        subset for the backbones) so that tab:iid is one comparable table.
- *Superseded: pre-v4 evals; v4 evals are new.*
  - [x] Re-run evals so the new `gamma_target` / `pot_threshold` arrays exist for the γ plots.
- *Superseded: pre-v4 FM checkpoint.*
  - [x] Eval `Energy_.../fm_mink_best.pth` to quantify the selection bug vs `latest`.
- *Superseded: pre-v4 FM run; carry the idea into Study 2 on v4.*
  - [x] Try `REWARD_FM_RETENTION_WEIGHT` 3 or 10, since FSS still fell at 1.0.
- *Superseded: pre-v4 checkpoints.*
  - [x] Evaluate `UNet_Ana_20260630_111918` (Minkowski 1e-4, 100 epochs) against `0731`
        (47 epochs, interrupted).

## 6. Roadmap — macro steps

These are **not in order**. The dependencies are noted. The theory, the extreme-definition
question and the regime design are developed in `RESEARCH_NOTES.md`.

### M1. Data analysis on the full dataset
Understand what the enlarged archive (2012 →) contains and what it can support, **before**
any retraining. Details to come. The tooling for the quality part exists
(`scripts/data_quality/`).
- Artefact screening policy: **reject clear errors only, keep imperfections, no labelled
  set** (DECISIONS §17). Still to fix: the rule set and thresholds, pixel masking vs tile
  rejection, the declutter rule, the static-clutter mask, and QIND as a covariate (not a
  screen). Talk to MCH (Nerini, Moret) first. EURADCLIM is the precedent (RESEARCH_NOTES §7).
- Product breaks in the archive (late 2015, 2017-09-29, 2024-07-05 ODYSSEY→NIMBUS): check homogeneity before
  pooling years.
- Rebuild the patch set with a quality column stored per patch, so a screen can change
  without a rebuild, and with **event-blocked splits**.
- The descriptive analysis M2 and M5 need: tail statistics, how γ curves of extreme events
  relate to those of ordinary ones, and how events distribute by season, region and regime.
- *Blocks:* M2, M3, and all tail-driven results.

### M2. New training with a cut-off distribution: o.o.d. extremes evaluation
Train with the upper tail removed, and evaluate on the held-out extremes (tab:ood). This is
the direct test of the central hypothesis (M5).
- Decide what "extreme" means first (RESEARCH_NOTES §2). The choice fixes how the cut is
  made: by intensity, by event type, or relative to local climate.
- The cut has to be made by **event** and **in time**, on the screened pool. A patch-level
  cut would leak the same storms through neighbouring tiles and frames (§5).
- *Needs:* M1.

### M6. Generalisation to an unseen product and region (added 2026-10-14)
Evaluate the v4-trained models on Italian DPC radar data, which OPERA never contains, with a
product × region ablation (OPERA test / RADKLIM over Germany / DPC on the OPERA-overlap strip /
DPC over interior Italy) and skill relative to a baseline. Details and steps: §5, "Evaluation:
generalisation". Complements M2 (unseen intensities) with unseen regions and products.
- *Needs:* a v4-trained model; DPC `srt1-adj` regridded to the OPERA grid.

### M3. Regime-aware Minkowski training
Classify each sample into a precipitation regime from the low-res input, the prediction and
its predicted Minkowski functionals, and make the structural loss regime-aware.
- Start from what ECMWF does. ecPoint's gridbox weather types are the closest analogue
  (RESEARCH_NOTES §4).
- Needs a regime definition first. That is open work.
- First exploration: whether regimes are recognisable from the low-res input and its
  analytic Minkowski functionals alone, and if not, from γ of the prediction
  (RESEARCH_NOTES §4 "To explore"). Reading list: RESEARCH_NOTES §8.
- *Needs:* M1 (regime statistics on clean data).

### M4. Fix the four competing losses, for the deterministic and FM models
Make the Study-1 comparison fair: every loss gets a demonstrably active weight under the same
budget, and the losses are implemented as rewards for FM. The protocol is in
RESEARCH_NOTES §5.
- Fix SSIM. Remove the silent `teacher=target` fallback in optical flow, or log it.
- Starting weights are set (2026-09-23, DECISIONS §16): minkowski 1e-4, spectral 1e-1,
  ssim 2e-2, wetarea 2e-2, opticalflow 2.5e-2, in `config.yaml` `STRUCTURAL_LOSS_WEIGHTS`.
  Run `bash scripts/hpc/losses_wrapper.sh` to train all five at these weights.
- Choose λ per loss by the gradient-norm rule plus a small bracket, with one fixed epoch
  budget, the last checkpoint evaluated (no λ-dependent "best" selection), and 3 seeds
  (DECISIONS §16).
- Add spectral / SSIM / wet-area / optical-flow reward paths to `reward_finetune.py`.
- *Independent of M1 for the fixes and the calibration. Final numbers should wait for the
  rebuilt data.*

### M5. Theory framework
Why training on Minkowski functionals should make a super-resolution model more robust to
unseen extremes: geometry as the transferable handle. This is the argument the paper rests
on. It becomes testable through M1 (is extreme geometry similar to ordinary geometry?) and
M2 (does the model extrapolate?). See RESEARCH_NOTES §1–3.
