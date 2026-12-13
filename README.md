# PFMFormer

Pattern-Future Memory Transformer for cellular traffic forecasting.

- `models/` — forecasting networks, decomposition prior and pattern memory
- `training/` — centralized and federated training
- `evaluation/` — forecast metrics
- `tests/` — CPU tests

## Quick start

Use Python 3.12 and CUDA-enabled PyTorch for training. Place preprocessed `train.npz`, `val.npz` and `test.npz` in `datasets/core/<city>/`.

```bash
python -m pip install -r requirements.txt
python -m unittest
```

### Milan or Shanghai

```bash
python -m training.fit milan 2026 shift fit
python -m training.fit milan 2026 shift evaluate
python -m evaluation.score milan outputs/milan-shift-2026/predictions.npz
```

Replace `milan` with `shanghai` for Shanghai.

### Trento

```bash
python -m training.trento 2026 shift fit
python -m training.trento 2026 shift evaluate
python -m evaluation.score trento outputs/shift-2026/predictions.npz
```

Federated training also requires `datasets/core/trento/public/geo_nodes_metadata.csv`.

```bash
python -m training.federated 2026
python -m evaluation.score trento outputs/fed-2026/test.npz
```
