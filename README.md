# Groundwater surrogate and inverse modelling

**Can a neural network stand in for a groundwater-flow solver, and can it recover an aquifer's hydraulic conductivity from the heads we observe?**

This repository holds the code, trained models and results from my physics-informed ML research internship at **IIT Bhubaneswar** (June–July 2026, remote), supervised by **Prof. Aatish Anshuman** (Civil Engineering). I extended it after the internship (December 2026) with more test samples, a head-noise study and a check inside the dataset itself.

Short answers:

1. **Forward problem: yes.** An encoder–dual-decoder CNN predicts the steady-state head field on held-out aquifers with **R² 0.992** (RMSE 4.1 cm). That is a fast stand-in for the numerical solver.
2. **Inverse problem: only with very precise heads.** Every search method matches the observed heads to a mean squared error of about 1e-5. At that level of fit the recovered conductivity is close to uncorrelated with the truth (two-stage PSO: mean R² 0.08). Matching heads much more tightly, from a start on the learned latent manifold, recovers about half the variance (R² 0.50). But Gaussian noise of **1 cm** on the heads removes this information completely. The dataset itself contains pairs of aquifers whose heads differ by about 1 cm but whose conductivity fields are unrelated.

![K recovery against head precision](results/figures/identifiability_vs_head_precision.png)

---

## Contents

- [The problem](#the-problem)
- [Approach](#approach)
- [Results: forward surrogate](#results-forward-surrogate)
- [Results: inverse modelling](#results-inverse-modelling)
- [What the inverse results mean](#what-the-inverse-results-mean)
- [Reproducing](#reproducing)
- [Repository layout](#repository-layout)
- [Limitations and notes](#limitations-and-notes)
- [Acknowledgements](#acknowledgements)

## The problem

Steady-state, two-dimensional confined groundwater flow:

$$\frac{\partial}{\partial x}\left(T\,\frac{\partial h}{\partial x}\right) + \frac{\partial}{\partial y}\left(T\,\frac{\partial h}{\partial y}\right) = q, \qquad T = 10\,K$$

| | |
|---|---|
| Domain | 600 m × 600 m, 31 × 31 nodes (Δx = Δy = 20 m) |
| Boundary conditions | head 10 m on the left edge, 9 m on the right edge, no flow across top and bottom |
| Sources / sinks | three pumping wells at (100, 450), (300, 115) and (500, 400) m, with rates 1000, 5000 and 2000 |
| Conductivity K | FFT Gaussian random fields with a power-law spectrum ‖k‖<sup>−3.5/2</sup>, scaled ×500 + 100; fields with any K ≤ 0 rejected |
| Solver (lab) | meshfree radial-basis-function collocation (multiquadric RBFs) |
| Outputs | head H, down-sampled to 16 × 16, plus Darcy velocities (porosity 0.3) |

The lab's Monte Carlo run produced **5,175 (K, H) pairs**. Heads span 1.86–10.00 m (mean 9.08 m). Conductivity spans 0.017–286 (mean 100, std 36.1).

![Dataset samples](results/figures/dataset_samples.png)

**Forward problem:** given K, predict H without calling the solver.
**Inverse problem:** given an observed H, estimate the K field that produced it. This is the question that matters in practice, because conductivity cannot be measured everywhere but heads can be measured at wells.

## Approach

```mermaid
flowchart LR
    K["K field<br/>31×31"] --> E["Encoder<br/>(CNN)"]
    E --> Z(("latent z"))
    Z --> DK["K decoder"] --> KH["K̂ (reconstruction)"]
    Z --> DH["H decoder"] --> HH["Ĥ (forward surrogate)"]
    HO["observed H"] -. "inverse: search z so that Ĥ(z) ≈ H_obs" .-> Z
    Z -. "read off K̂(z)" .-> KEST["estimated K"]
```

Both branches share one latent vector. Training uses the loss α·MSE(K̂, K) + β·MSE(Ĥ, H) with α = 1 and β = 5. After training the weights are frozen and the inverse problem becomes a search in the latent space. We search for a z whose decoded heads match the observation, then read the conductivity off the K decoder.

### Models

| | **EDCNN** (main model) | **DualDecoderCNN** (first model) |
|---|---|---|
| Latent size | 128 | 64 |
| Encoder | 2 × (conv 3×3 → ReLU → max-pool) → linear | 3 strided convs with BatchNorm and LeakyReLU → linear; K padded 31 → 32 |
| Decoders | linear → 2 transposed convs → sigmoid → bilinear resize | linear → 3 transposed convs with BatchNorm; K cropped 32 → 31 |
| Parameters | 478,210 | 304,818 |
| Data | min-max normalised, 80/10/10 split (4,140 / 517 / 518) | raw physical units, all 5,175 samples |
| Training | Adam 1e-3, batch 32, up to 1,000 epochs, ReduceLROnPlateau (×0.5, patience 50), stop if validation head MSE ≤ 1e-5 | Adam 1e-3, batch 32, 100 epochs |
| Checkpoint | `weights/edcnn_128d.pth` | `weights/dual_decoder_64d.pth` |

### Inverse methods

All of them are in `src/gwsurrogate/inverse.py`. The PSO variants are listed in the order I developed them during the internship. Each one fixed a failure of the one before.

| Method | Idea | Failure it addressed |
|---|---|---|
| PSO, unconstrained | 150 particles, 300 iterations, start from N(0, 2²), objective = head MSE only | (first attempt) |
| PSO + latent prior | start from the encoder's latent distribution; add the penalty λ‖(z − μ)/σ‖² with λ = 0.05; clip to μ ± 3σ; inertia 0.9 → 0.4 | the unconstrained swarm wandered into regions where the sigmoid K decoder saturates, giving blocky 0/1 fields |
| PSO + annealed prior | as above, with λ annealed from 0.05 to 0.0005 | a fixed λ dominated the objective and pulled every estimate to the "average" K |
| PSO, two-stage | 120 iterations with λ = 0.05 to anchor the swarm, then reset the swarm's memory and kick velocities, then 180 iterations with λ = 0.001 | with annealing, the swarm's personal and global bests stayed locked near the mean, because PSO memory does not forget when λ changes |
| Gradient search | Adam on z through the differentiable H decoder (1,500 steps, lr 0.01), from a random start or from the latent mean μ | (alternative to PSO) |

## Results: forward surrogate

EDCNN on the **held-out test set** (518 aquifers never seen in training):

| Field | R² | RMSE | MAE |
|---|---|---|---|
| Head H | **0.9923** | 0.0050 normalised = **4.1 cm** | 2.0 cm |
| Conductivity K (reconstruction) | **0.9452** | 0.0295 normalised = 8.4 | 6.7 |

Validation set: H R² 0.9929 (RMSE 0.00485 normalised, 3.9 cm), K R² 0.9456.

The 64-D DualDecoderCNN reaches **H R² 0.9934** (RMSE 3.8 cm, MAE 3.2 cm) and **K R² 0.9256** (RMSE 9.9). It was trained on all samples, so these are in-sample figures. All numbers are produced by `scripts/evaluate.py` and stored in [`results/metrics.json`](results/metrics.json).

![Surrogate predictions on a test aquifer](results/figures/surrogate_test_predictions.png)

Head errors concentrate around the strongest well, at (300, 115) m, where the drawdown cone is sharpest. K reconstruction errors are largest along the top row and right column. This is an architecture artefact: two 2 × 2 max-pools on a 31 × 31 input (31 → 15 → 7) silently drop the last row and column.

<details>
<summary>Training curve (from the internship run)</summary>

![Training curve](results/figures/edcnn_training_curve.png)

</details>

## Results: inverse modelling

These are 20 held-out test aquifers, one inversion per method per aquifer, with K and H in normalised units. They are produced by `scripts/run_inversion.py` and stored in [`results/inversion.json`](results/inversion.json).

| Method | Head misfit (median MSE) | K R², mean ± sd | K R², best |
|---|---|---|---|
| PSO, unconstrained | 1.8e-5 | −5.62 ± 1.95 | −3.31 |
| Gradient, random start | 9.0e-6 | −3.59 ± 1.47 | −0.86 |
| PSO + latent prior | 4.6e-5 | −0.06 ± 0.16 | 0.15 |
| PSO + annealed prior | 3.6e-5 | −0.08 ± 0.11 | 0.05 |
| **PSO, two-stage** | 1.1e-5 | 0.08 ± 0.08 | 0.30 |
| Gradient, 64-D model, latent-mean start | 3.5e-6 | 0.19 ± 0.15 | 0.39 |
| **Gradient, 128-D model, latent-mean start** | **1.0e-7** | **0.50 ± 0.13** | **0.74** |

![Inverse methods summary](results/figures/inverse_methods_summary.png)

![Inverse estimates for one aquifer](results/figures/inverse_estimates_sample0.png)

During the internship I tested the PSO variants on 5 samples. Every one reached a head MSE of about 1e-5, and the best per-sample K R² was 0.17. The 20-sample re-run above confirms that picture. The gradient-search rows with a latent-mean start, the noise study and the dataset check below were added in December 2026.

## What the inverse results mean

**1. A good head fit does not imply a good conductivity estimate.** Methods with almost the same head misfit produce K fields ranging from noise (R² −5.6) to the bland mean field (R² ≈ 0). Six independent two-stage PSO runs on one aquifer all fit the heads to about 1.0e-5. They agree with each other (mean pairwise R² 0.28) more than with the truth (R² 0.05–0.15), so the latent prior is deciding the answer, not the data.

**2. The non-uniqueness lies in the physics, not in the network.** For each test aquifer, I found the training aquifer with the closest head field, with no model involved. The median head MSE between the pair is 6.3e-6, which is smaller than the surrogate's own error. Yet their conductivity fields have a median R² of **−0.14**. The figure below shows one such pair: the heads differ by an RMSE of 1.0 cm, and the conductivity fields are unrelated.

![Same heads, different aquifers](results/figures/same_heads_different_aquifers.png)

**3. Information about K sits in millimetre-scale head detail.** Along a gradient-search path the head misfit falls from 1e-5 to 1e-7, and the K R² climbs from about 0.1 to 0.5–0.7. It then drifts down as the optimiser over-fits. Adding Gaussian noise to the observed heads shows how fragile this is:

| Head noise (std) | 0 | 2.5 mm | 5 mm | 1 cm | 2 cm | 4 cm |
|---|---|---|---|---|---|---|
| K R² (mean of 20) | 0.50 | 0.45 | 0.33 | −0.01 | −1.09 | −2.91 |

Field head measurements are often only accurate to about a centimetre, and the surrogate's own forward error is 4 cm. So with 16 × 16 heads, three wells and no other data, this inverse problem is **practically non-identifiable**. A well-fitted latent inversion should be read as one plausible aquifer, not as the aquifer. Useful next steps would be to add information (pumping tests at several rates, sparse direct K measurements, or a transient response) and to quantify uncertainty with an ensemble or a Bayesian posterior instead of returning one point estimate.

## Reproducing

```bash
git clone https://github.com/Shrey-tri-coder/groundwater-surrogate-inverse-modelling.git
cd groundwater-surrogate-inverse-modelling
pip install -r requirements.txt        # or: pip install -e .
pytest -q                              # fast checks, no dataset needed
```

With the lab dataset in `data/` (see [`data/README.md`](data/README.md)):

```bash
python scripts/evaluate.py             # forward metrics   -> results/metrics.json
python scripts/run_inversion.py        # inverse study     -> results/inversion.json  (about 3 min on a CPU)
python scripts/make_figures.py         # all figures       -> results/figures/
python -m gwsurrogate.train            # retrain the EDCNN from scratch
```

Without it, generate a comparable synthetic dataset with the stand-alone finite-difference solver and retrain:

```bash
python -m gwsurrogate.simulate --n 5175 --out data/synthetic
python -m gwsurrogate.train --data data/synthetic
```

Using the models directly:

```python
import torch
from gwsurrogate import load_edcnn
from gwsurrogate.inverse import gradient_inversion, latent_stats

model = load_edcnn("weights/edcnn_128d.pth")          # expects min-max normalised K
k_hat, h_hat = model(k_batch)                         # (N,1,31,31) -> (N,1,31,31), (N,1,16,16)

z_mean, _ = latent_stats(model.encode, k_train)       # encoder statistics on the training set
res = gradient_inversion(model.decode_h, model.decode_k, h_obs, 128, z0=z_mean[None])
res.k_est, res.h_mse
```

## Repository layout

```
src/gwsurrogate/
    models.py      EDCNN (128-D) and DualDecoderCNN (64-D); checkpoint-compatible
    data.py        loading, min-max scaling, the fixed 80/10/10 split
    train.py       EDCNN training loop (python -m gwsurrogate.train)
    inverse.py     gradient search and the four PSO variants
    simulate.py    independent finite-difference data generator
    metrics.py     field-level R², RMSE, MAE
scripts/           evaluate.py, run_inversion.py, make_figures.py
weights/           trained checkpoints (1.9 MB and 1.2 MB)
results/           metrics.json, inversion.json, figures/
notebooks/         the internship notebook (final run) with outputs
archive/           original week-2 scripts, kept for the record
tests/             pytest checks
```

## Limitations and notes

- **The dataset and solver are not included.** They belong to Prof. Anshuman's group. The released weights and all reported numbers come from that dataset. `simulate.py` is my own simpler finite-difference version: it is good for running the pipeline, but its heads differ from the RBF solver's.
- **The 64-D model has no held-out evaluation**, because it was trained on all 5,175 samples. The 128-D EDCNN is the model to compare against.
- **The inverse study uses 20 test aquifers and one run per method each.** PSO is stochastic, so expect the per-sample values to vary by a few hundredths between seeds.
- **The setting is synthetic and idealised:** it assumes a known K-field prior, known boundary conditions and well rates, and a dense 16 × 16 head grid. Real settings are harder, not easier.
- The edge artefact from max-pooling an odd-sized input could be removed by padding K to 32 × 32, as the 64-D model does.

## Acknowledgements

I thank **Prof. Aatish Anshuman** (IIT Bhubaneswar) for supervising the internship, setting the problem, and providing the RBF groundwater-flow solver and the Monte Carlo dataset. The 1e-5 head-MSE training target was his. Any errors in the modelling or the interpretation are mine.

**Author:** Shreyansh Tripathi, B.Tech. Civil Engineering, IIT Bombay — [GitHub](https://github.com/Shrey-tri-coder)

Code released under the MIT licence. The dataset and solver are not covered by it.
