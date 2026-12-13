# PFMFormer

Pattern-Future Memory Transformer for cellular traffic forecasting in mobile networks.

PFMFormer uses a calendar-aligned spatial Transformer, a decomposition prior and a fixed bank of history–future pairs. It retrieves normalized histories, restores their continuations to the current traffic scale and applies gated residual corrections. During training, Shift rescales recent traffic, retrieved continuations and targets while keeping calendar windows fixed.

## Quick start

Use Python 3.12 with a CUDA-enabled PyTorch installation for the training scripts. The synthetic tests run on CPU without the datasets.

~~~bash
python -m pip install -r requirements.txt
python -m unittest -v
~~~

## Data contract

This repository contains the core model, training and scoring code. It excludes datasets, trained weights, third-party baselines and experiment logs. The training scripts expect preprocessed, consecutive windows at ten-minute resolution. Place them under the repository root or set MOBILEPLUS_ROOT to the directory containing datasets/.

~~~text
datasets/core/
  milan/      train.npz  val.npz  test.npz
  trento/     train.npz  val.npz  test.npz
  shanghai/   train.npz  val.npz  test.npz
  trento/public/geo_nodes_metadata.csv
~~~

Each NPZ contains x and y in original traffic units. The x shape is (windows, 12, nodes, channels + 2). Append time of day as a fraction of a day and weekday as an integer from 0 to 6. The y shape is (windows, 12, nodes, channels). Each origin advances by one step. The original train, validation and test sizes are 6,233, 1,335 and 1,337. The loader drops the final 11 training and validation origins to prevent overlapping targets across splits.

| City | Input nodes | Scored nodes | Channel order |
| --- | ---: | ---: | --- |
| Milan | 182 | 182 | SMS, calls, Internet |
| Trento | 95 | 94 (indices 0–93) | SMS, calls, Internet |
| Shanghai | 320 | 320 | call duration, call count |

Federated Trento also requires node_id and grid_row in the metadata CSV. Integer division of grid_row by two defines five spatial groups of 10, 18, 23, 24 and 20 nodes.

## Centralized experiments

Use seeds 2026–2030. Run fit and evaluate in separate processes with the same seed and variant. Each fit writes to a fixed run directory in outputs/. Back up previous outputs before repeating a fit with the same arguments.

~~~bash
python fit.py milan 2026 shift fit
python fit.py milan 2026 shift evaluate
python score.py milan outputs/milan-shift-2026/predictions.npz

python fit.py shanghai 2026 shift fit
python fit.py shanghai 2026 shift evaluate
python score.py shanghai outputs/shanghai-shift-2026/predictions.npz

python run.py 2026 shift fit
python run.py 2026 shift evaluate
python score.py trento outputs/shift-2026/predictions.npz
~~~

The original centralized Trento experiment uses run.py and periodic_pfm.py. Its recipe options are ema (no Shift), shift and balanced. Trento test results informed the selection of Shift, so the Trento comparison is exploratory.

The multi-city trainer fit.py uses network.py. Its branch arguments include shift (full), noshift (full without augmentation), base (backbone), dec (backbone with prior) and mem (backbone with memory). Branch ablations retain Shift. The unfiltered diagnostic bypasses time masking and is unsuitable for causal evaluation.

## Federated Trento Internet

~~~bash
python fed.py 2026
python score.py trento outputs/fed-2026/test.npz
~~~

Use seeds 2026–2028. This single-GPU simulation uses five clients and a maximum of 300 rounds. Node embeddings and memory stay local. The single-channel model is in single.py.

## Implementation notes

- The forecasting networks are named PeriodPFM. The PFMFormer class in pfmformer.py supplies the memory operations used by the trainers. The same file defines DecompositionPrior.
- Evaluation requires the matching model.pt, selected.json and memory_indices.pt from centralized training. The memory is rebuilt from training data.
- score.py reports MAE, RMSE and R² pooled over nonzero targets by channel and by forecast lead. Forecast origins must run from 7580 through 8916.
- The exported code was checked against archived seed-2026 centralized checkpoints on an NVIDIA H20. The three prediction files matched their archived SHA-256 hashes. Exact retraining across environments is not guaranteed.
