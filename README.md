# CMA-CVAE

Code, data and results for **"A Memory-Augmented Conditional VAE for Activity-Guided Molecular Design in Breast Cancer."**

A conditional VAE generates molecules conditioned on measured potency against the MCF7 breast cancer line (NCI-60 GI50). The condition reaches the decoder as a latent-and-condition-derived **memory bank** read at every generation step, rather than as a scalar concatenated onto the step input. Classifier-free guidance is then applied at inference through a learned null embedding, and conditional response is measured with the **Condition Response Score (CRS)**, a predictor-free diagnostic with a calibrated null.

---

## Repository layout

```
notebooks/CMA_CVAE_MCF7.ipynb   the full pipeline, with executed cell outputs
analysis/make_numbers.py        recomputes every number in the paper -> NUMBERS.json
analysis/make_figures.py        regenerates Figures 1-3 as vector PDFs
data/selfies/                   results for the SELFIES configuration (Table I)
data/smiles/                    results for the SMILES configuration (Table II, library design)
figures/                        the three figures as they appear in the paper
NUMBERS.json                    output of make_numbers.py, committed for comparison
```

## Reproducing the paper's numbers and figures

No GPU and no raw data needed — these run from the committed result files:

```bash
pip install -r requirements.txt
python analysis/make_numbers.py     # writes NUMBERS.json
python analysis/make_figures.py     # writes figures/fig1..fig3 .pdf
```

`make_numbers.py` recomputes every figure quoted in the paper — the architecture ablation, the guidance sweep and CRS, the representation comparison, the library funnel, the medicinal-chemistry filters and the docking test. `make_figures.py` regenerates all three figures; they come out pixel-identical to the versions in the paper.

## Re-running the pipeline from scratch

The notebook was run in Google Colab with a mounted Drive. Two things must be set first:

1. **`ROOT`** in the imports cell points at a Drive folder (`.../cmacvaeNov26`). Change it to your own path. The folder needs a `raw/` subdirectory.
2. **Raw data** is not redistributed here. Place two files in `raw/`:
   - `MCF7_GI50.csv` — the NCI-60 GI50 release, from the NCI Developmental Therapeutics Program (<https://dtp.cancer.gov/>)
   - `nsc_smiles.csv` — NSC identifier to SMILES, from the same source

   The pipeline reads `AVERAGE` as `log10 GI50` in molar units and converts to `pGI50 = -log10 GI50`.

Then set `WIPE = True` in cell `0.1` for a clean build, choose `representation` in `CFG` (`'selfies'` or `'smiles'`), and run top to bottom. Full training is five arms × three seeds for 40 epochs, plus two pilot sweeps; budget several GPU-hours.

## What the notebook does, step by step

### Setup
- **Mount Drive and install dependencies** — `selfies`, `rdkit`, `fcd_torch`.
- **0.1 Delete stale caches** — `WIPE = True` forces every cached stage to rebuild. Left `False` for incremental runs.
- **Imports, CONFIG, compatibility shims, atomic saves** — the single `CFG` dict holding every hyperparameter (below). Saves are atomic so an interrupted run cannot leave a half-written cache.
- **Progress dashboard** — prints which stages are cached and which will be computed.

### Step 1 — Data
- **1.1 Load the GI50 release** and **1.1b NSC → SMILES** — join the activity records to structures by NSC identifier.
- **1.2 Filter / censor / aggregate** — restrict to the MCF7 records, handle censored values at the assay concentration limits, and aggregate replicate measurements per compound.
- **1.3 Standardize structures** — RDKit standardisation, keeping molecules of 6–50 heavy atoms with MW ≤ 600.
- **1.4 SELFIES encoding + vocabulary** — tokenise to the chosen representation and build the vocabulary; sequence length is capped at the 99th percentile of the token-length distribution.
- **1.5 Scaffold split (80:10:10) + scaling + data fingerprint** — split by Bemis–Murcko scaffold. Roughly 95% of scaffold groups are singletons, so the group ordering is shuffled under a fixed seed before sorting by size; without that the sort degenerates to alphabetical order. A fingerprint of the processed data is recorded so later stages can detect a changed input.
- **1.6 DataLoaders, GEN_LEN, TOK_PER_MOL, decode helpers** — `TOK_PER_MOL` is the corpus mean token count, used to normalise the KL term so its weight is identical across examples.

### Step 2 — Models
- **2.1 CVAE** — GRU encoder and decoder, 64-dimensional embedding and latent, 256 hidden units. Five conditioning arms share this backbone:

  | arm | conditioning pathway |
  |---|---|
  | `baseline` | condition concatenated onto the decoder step input |
  | `noattn` | **proposed**: condition and latent synthesised into an 8-slot memory bank, read every step |
  | `film` | feature-wise linear modulation of the output logits |
  | `attn` | condition-shifted attention over the memory |
  | `cma` | attention and FiLM together |

- **2.2 Mechanism sanity checks** — asserts each mechanism is actually live, so an arm cannot silently reduce to the baseline.

### Step 3 — Training
- **3.1 Training loop** — per-token reconstruction plus a free-bits KL term, with β annealed linearly over the first ten epochs.
- **3.2 Pilot A: β sweep on reconstruction** — picks `beta_max` on reconstruction quality and prior validity before the main runs. β is defined per molecule.
- **3.3 Pilot B: FiLM stability** *(gate)* — checks the FiLM scale cannot compound across decoding steps; raises rather than continuing if it can.
- **3.4 Full training: 5 arms × 3 seeds** — 40 epochs each, best epoch kept per run.

### Step 4 — Evaluation
- **4.1 Metrics** — validity, uniqueness, novelty and internal diversity, following MOSES. Validity is measured at the requested condition, not pooled across conditions.
- **4.2 ChemNet activations + Fréchet** — FCD via `fcd_torch`. `require_chemnet_fcd=True` makes the run refuse to report a descriptor fallback under the name FCD.
- **4.3 Paired sensitivity + CRS** — CRS is the distance between samples drawn at a low and a high condition, divided by a within-condition resampling floor obtained from disjoint subsamples drawn *without* replacement. Subsample size `crs_m` is fixed across arms so CRS cannot be confounded with validity. A permutation test over shuffled condition labels gives the null.
- **4.4 Evaluate every arm × seed** and **4.5 Summary** — aggregate to mean ± sd over seeds. Runs whose capped fraction exceeds `capped_frac_max` are treated as degenerate and excluded from both tables and figures.
- **4.6 Figures** and **4.7 Property shift vs condition** — property response across a grid from the low to the high condition.

### Step 5 — Guidance and downstream design
- **5.1 Guided decoding scan** — classifier-free guidance adapted to the autoregressive decoder: conditional and unconditional token logits are extrapolated by a guidance scale `w`. At `w = 1` this reduces exactly to the base conditional model.
- **5.2 Condition-dropout fine-tuning + full guided sweep** — a short fine-tune in which the condition is replaced by a **learned null embedding** with probability `p_drop`, held as a parameter outside the network so architecture and parameter count are unchanged. Then CRS and validity are measured across the sweep.
- **5.3 Chemical-plausibility audit across guidance scale** — radical and macrocycle fractions, SA and QED. This is what motivates choosing the operating scale by a chemistry constraint rather than by maximum steering: validity alone does not see these failures.
- **5.4 Chemistry baseline** — the same audit on the training data, so generated chemistry is judged against the corpus rather than in the abstract.

### Key configuration

```
representation  'selfies' | 'smiles'      emb_dim 64   hidden 256   latent 64
min_heavy 6   max_heavy 50   max_mw 600   len_pct 99
n_mem 8   film_scale 0.03   film_on_state False
batch_size 128   lr 1e-3   epochs 40   grad_clip 5.0
beta_max 0.1 (per molecule)   anneal_epochs 10   free_bits 0.02
n_sample 5000   crs_m 1500   crs_K 5   crs_reps 40   crs_perm 100
seeds [0, 1, 2]   capped_frac_max 0.2
```

## A note on the committed notebook outputs

The notebook is committed **with the outputs of one top-to-bottom execution** (execution counts 1–28, no re-runs out of order). Read the outputs with two things in mind:

- `CFG['representation']` is `'smiles'` in this execution, and caching was on (`WIPE = False`). The Step 1–4 cells therefore report `[cached]` for the data stages and for all fifteen arm × seed evaluations, and the tables they print are the **SELFIES** architecture ablation carried over from the earlier `representation='selfies'` execution. Those printed values match `data/selfies/per_run.csv` exactly.
- The Step 5 cells ran fresh and produced the **SMILES** guidance sweep and chemistry audit, which match `data/smiles/`.

So the committed outputs span both configurations. Both sets of result files are in `data/`, and `analysis/make_numbers.py` reads both. To get a single-configuration run end to end, set `WIPE = True`, pick one `representation`, and run top to bottom.

## Data files

`data/selfies/` — `per_run.csv` (5 arms × 3 seeds; Table I), `guided_sweep.csv` (CRS and validity across `w`, per arm and seed; Table I and Figure 2), `validity_extremes.csv`, `chem_audit.csv` (Table II).

`data/smiles/` — `per_run.csv`, `guided_sweep.csv`, `validity_extremes.csv`, `chem_audit.csv` (Table II), `analogues.csv` and `scaffold_retention.csv` (seeded analogue generation; Figure 3), `seed_compounds.csv` (the twelve seeds), `medchem.csv` (Lipinski, Veber, PAINS, BRENK, NIH), `final_candidates.csv` (the twenty ranked candidates), `tier1_similarity.csv`, `transfer.csv`, `docking_789795.csv`.

On the docking file: candidate scores did not separate from random training molecules, so **no binding claim is made** anywhere in the paper. It is included so that result is inspectable.

## What is not in this repository

- **Raw NCI-60 data** — redistributed by DTP, not here. See above for how to obtain it.
- **Model checkpoints** — too large to commit. Retrain with the notebook, or open an issue.

## License

Not yet chosen. Until a `LICENSE` file is added, default copyright applies and reuse terms are undefined — add one before relying on this for anything.
