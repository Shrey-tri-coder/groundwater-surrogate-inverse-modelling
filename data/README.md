# Data

The scripts expect two NumPy arrays in this folder:

| File | Shape | Content |
|---|---|---|
| `Problem1-k_fields_HR_.npy` | (5175, 31, 31) | hydraulic conductivity K on the 31x31 node grid, indexed `[ix, iy]` |
| `Problem1-heads_HR_.npy` | (5175, 16, 16) | steady-state hydraulic head H in metres, down-sampled from 31x31 |

## Where the results in this repository come from

The 5,175-sample Monte Carlo dataset was generated at IIT Bhubaneswar with
Prof. Aatish Anshuman's meshfree radial-basis-function groundwater-flow
solver. The dataset and the solver belong to his group and are **not
redistributed here**. Researchers who want the original data should contact
the Department of Civil Engineering, IIT Bhubaneswar.

Summary of the original data (reproduced by `scripts/evaluate.py`):

| | min | max | mean | std |
|---|---|---|---|---|
| K | 0.017 | 286.46 | 100.0 | 36.13 |
| H (m) | 1.857 | 10.000 | 9.076 | 0.468 |

No NaN or Inf values; 80/10/10 split with `random_state=42` gives 4,140 / 517 / 518 samples.

## Running without the lab data

`gwsurrogate.simulate` is an independent finite-difference re-implementation
of the same problem (same domain, boundary conditions, wells and random-field
recipe). It writes files with the same names and shapes:

```bash
python -m gwsurrogate.simulate --n 5175 --out data/synthetic
python -m gwsurrogate.train --data data/synthetic --epochs 300
```

Its heads are not identical to the RBF solver's (well drawdowns are roughly
twice as deep), so retrain on it rather than using the released checkpoints.
