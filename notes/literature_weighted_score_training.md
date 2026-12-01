# Weighted proper scores as training losses for generative models: the literature gap

Written 2026-12-01 for the FM `pixel_tw` reward (EXPERIMENTS G3). The question: has anyone trained or fine-tuned a
generative model of precipitation with a threshold-weighted CRPS (twCRPS) or weighted energy score, and has anyone
compared that against the same model trained on the unweighted score?

## The claim we can make

**No spatial generative precipitation model (diffusion, flow matching, GAN) has been trained or fine-tuned with a
twCRPS or weighted energy score as its loss or reward. No study has compared CRPS-trained and twCRPS-trained versions
of one such model.** Our `pixel` vs `pixel_tw` rewards are that comparison: the same fair pixel energy score, without
and with the chaining function v of the weight 1/P(Y >= u), both at gradient-norm parity.

How sure we are, by part:

- *The weighted-score-training idea itself is not new.* Established for univariate wind post-processing (papers 1-3
  below, all opened). Any text must cite them and frame our contribution as the spatial, precipitation, generative
  version and the ablation inside it.
- *No precedent for spatial generative precipitation.* Our own search result, not a proven absence. About 35
  searches and page opens over two passes (2026-12-01): arXiv, publisher pages, the citations of Allen et al. 2022 and Wessel et
  al. 2025 that the searches surfaced, and the CRPS-trained weather generators. Forward citations of
  arXiv:2506.13687 checked 2026-12-01 (below): none is a precedent. **Not done:** forward citations of Allen,
  Ginsbourger & Ziegel (heavily cited, the larger check), Google Scholar itself (it indexes theses and workshop
  papers the two APIs miss), and conference proceedings (NeurIPS / ICLR climate workshops, EGU / AMS abstracts).
  Workshop papers and abstracts are the most likely place for a missed precedent, because they are poorly indexed
  and the idea follows naturally from 2506.13687 (June 2025). I would put the chance that a close precedent exists
  somewhere at "plausible, not likely"; the forward-citation result lowers it a little. This is a judgement, not a
  measurement.
- *Where a missed paper would most likely sit:* (a) CRPS-trained precipitation generators that added an intensity
  weight (cGAN post-processing, Harris et al. lineage; nowcasting with importance sampling); (b) diffusion or
  flow-matching fine-tuning with scoring-rule rewards (RMMD-style), since that literature is from 2026 and moving
  fast; (c) papers that use "weighted CRPS" loosely for an outcome-weighted (improper) loss. Group (c) would not be
  a precedent for a proper weighted score, but a reviewer may cite it.

## Papers opened and read (2026-12-01)

1. **Wessel, Schillinger, Kwasniok & Allen, "Enforcing tail calibration when training probabilistic forecast
   models", arXiv:2506.13687 (v1, June 2025).** The closest precedent. UK 10-m wind at 124 stations, MOGREPS-G
   inputs. Models: EMOS, a distributional regression network, and a conditional generative model (latent Normal
   noise plus covariates mapped to a univariate sample, 250 samples per forecast). Loss: CRPS + gamma * twCRPS,
   weight 1{z > 12.5 m/s} (about q0.975), computed from samples. The generator is pre-trained on CRPS, then
   fine-tuned, and compared against the CRPS-only version of the same model, 100 copies each. At gamma = 5,
   tail-miscalibration skill improves by +49% with overall calibration about unchanged. A direct tail-calibration
   penalty gives +57%, at about 1% CRPS cost and much worse overall calibration. They stress a body-tail trade-off,
   and that training on a weighted score does not guarantee tail calibration. Limits: univariate, wind, no spatial
   field, no precipitation. (A search snippet lists IJF 2026; not verified.)
2. **Wessel, Ferro, Evans & Kwasniok, "Improving probabilistic forecasts of extreme wind speeds by training
   statistical post-processing models with weighted scoring rules", Mon. Wea. Rev. 153 (2025), arXiv:2407.15900.**
   EMOS trained with twCRPS (indicator weight at q0.8 / q0.9) against the same EMOS trained with CRPS: extremes
   improve, the bulk gets worse ("a distribution body-tail trade-off"); linear pooling and blended training reduce
   it. High thresholds need more data and can give badly misspecified models.
3. **Hakvoort, Francois, Whan & Dirksen, "Improving statistical postprocessing for extreme wind speeds using tuned
   weighted scoring rules", arXiv:2503.07374 (2025).** Linear EMOS and CNNs, weight w(z) = c + Phi((z - mu)/sigma)
   tuned by multi-objective optimisation (CRPS and twCRPS). Linear models show a strong body-tail trade-off. For
   CNNs a tuned weight improves extremes without a significant bulk loss. The best weight is model-specific.
4. **Allen, Ginsbourger & Ziegel, "Evaluating forecasts for high-impact events using transformed kernel scores",
   arXiv:2202.12732 (SIAM/ASA JUQ 2023 per the search listing; journal page not opened).** twCRPS is a kernel score
   and equals the CRPS of v(X) and v(y), with v the chaining function. This gives weighted versions of the energy
   and variogram scores. Weighting a score by the observed outcome makes it improper. This is the reference for
   `pixel_tw`: it replaces the `[CITE?]` in its docstring (`src/trainers/reward_finetune.py`).

Opened, and **not** precedents (unweighted training, or twCRPS for evaluation only):

- arXiv:2610.26486, Metzl et al., "How wet-biased datasets shape the training and mislead the evaluation of
  generative precipitation nowcasting". EDM diffusion. twCRPS (tau 10 dBZ) is used only for evaluation; training
  varies the data sampling. The search snippet suggesting twCRPS training was wrong.
- FGN, Alet et al., arXiv:2506.10772: per-location CRPS on marginals.
- AIFS-CRPS, Lang et al., arXiv:2412.15832: almost-fair CRPS.
- Pacchiardi et al., JMLR 2024, arXiv:2112.08217: generative networks trained by scoring-rule minimisation.
- EnScale, Schillinger et al., arXiv:2509.26258: energy-score-trained generative downscaling, including
  precipitation.
- IRENE, Camilletti et al., arXiv:2609.17175: radar nowcasting, afCRPS plus importance sampling.
- Raeth & Ludwig, arXiv:2607.01171: energy score plus a decision-cost term. The weighting comes from decisions,
  not thresholds.

Not opened or not resolvable from the abstract (**unverified**; check before claiming novelty in print):

- HRRRCast, Abdi et al., arXiv:2610.36186: "moderate sigmoid-weighted loss reweighting" for precipitation. Base
  loss and weight unknown; probably an intensity-reweighted (not proper weighted-score) loss.
- Harris et al. 2022, arXiv:2204.02028: a snippet mentions a pixel-wise CRPS content-loss ablation.
- PrecipCorrDiff, arXiv:2610.19994: an extremes loss of unstated form.
- Pic et al., arXiv:2407.02125: precipitation U-Net with a scoring-rule loss of unstated form.
- DGMR, arXiv:2104.00954: intensity-weighted loss (not opened).
- RMMD, arXiv:2606.30414: unweighted CRPS reward on GenCast (snippet only).

## What our result adds, and how it relates

- Wessel et al. 2506.13687 found that the weighted fine-tune improves the tail of a CRPS-pretrained generator.
  Our pixel / pixel_tw pair says the same for a spatial flow-matching model on precipitation: the unweighted pixel
  CRPS reward was inactive (validation reward flat for 10 epochs, eval inside the control's seed spread), and the
  weighted one moved every tail column. One seed each; seeds 43 / 44 of the weighted row are queued.
- Their body-tail trade-off shows up here as +8% member MAE for pixel_tw cut against +3% for Minkowski-truncated.
- An untested alternative: pixel's parity weight was too small to matter rather than the weights being decisive.
  A pixel run at ~10x parity would separate the two.

## Forward citations of arXiv:2506.13687 (checked 2026-12-01)

Sources: OpenAlex (9 citing works) and the Semantic Scholar API (8), the same set apart from one each. Google
Scholar was not queried (it blocks automated access). Screened by opening each arXiv page (abstract, HTML where the
abstract did not settle it):

- **EnScale**, Schillinger, Samarin, Shen, Knutti & Meinshausen, arXiv:2509.26258 (JAMES 2026,
  doi:10.1029/2025MS005593): multivariate generative downscaling (tas, pr, sfcWind, rsds) trained with the plain
  energy score. "EnScale-t" is the temporally consistent variant, not a tail-weighted one (the earlier search
  snippet suggesting otherwise was wrong). The paper names weighted proper scoring rules as losses for extremes as
  future work (wording from a model summary of the HTML, not checked verbatim), and notes that for extremes the
  method "seems to partly emulate the pooled distribution". So the group closest to this idea has flagged it as open.
- Loer, Schillinger & Sippel, arXiv:2606.02550: engression autoencoders on CESM2 temperature, unweighted energy
  score.
- Wessel & Allen, arXiv:2610.10076: post-hoc recalibration for outcome regions, not a training loss.
- Wessel, Spuler, Ferro, Kretschmer & Sippel, arXiv:2610.20519: evaluation of probabilistic AI models on heat
  extremes, no training (abstract only).
- Laajil et al. arXiv:2601.22895 and Desobry et al. arXiv:2510.21273: pre-rank calibration penalties, no weather,
  no tail weighting.
- Schwarzer & Niekum arXiv:2605.15134: fine-tuning language-model agents for forecastable tail risk.
- arXiv:2603.08206 (distributional regression with tabular foundation models, evaluated with proper scores): title
  only, not opened; tabular, so not a candidate.

Verdict: no citing work trains a model, generative or not, on a weighted score for precipitation or for spatial
fields. The gap stands as stated above.
