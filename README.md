# QualityLens

[![Open in Hugging Face Spaces](https://huggingface.co/datasets/huggingface/badges/raw/main/open-in-hf-spaces-md-dark.svg)](https://huggingface.co/spaces/dvarfe/IQA-Interpretation)

Train Sparse Autoencoders (SAEs) on internal activations of Image Quality Assessment (IQA) models, then analyze which SAE features correlate with distortions.

## Package layout

```
QualityLens/
├── training/           # SAE training framework
│   ├── cli.py          # Unified CLI entry point
│   ├── trainer.py      # Training loop and Trainer class
│   ├── models/         # SAE architectures
│   ├── losses/         # BaseSaeLoss + registry
│   ├── data/           # HuggingFace dataloaders
│   └── iqa_backends/   # Per-IQA-model hook and config logic
├── analysis/           # Post-training analysis, metrics, dashboard
│   └── tools/          # One-off data/cache maintenance scripts
├── notebooks/
│   └── demo.ipynb      # Demonstration notebook
```

## Analysis demo

From `QualityLens/`:

```bash
python analysis/tools/cache_activations.py   # build activation cache first
jupyter notebook notebooks/demo.ipynb
```

Configure paths and the analysis pipeline in `default_configs/sae_vis_config.json` or via `SAE_VIS_CONFIG_PATH`:

- `SELECTOR_CONFIGS` — compute distortion metrics and pick top-k features (`name` + `params`, e.g. `topk_auc` with `category` / `level`)
- `FEATURE_FILTERS`, `HEATMAP_*`, `CORR_TOP_K` — filters, overlays, heatmap width
- `SCATTER_*` — scatter-plot defaults (see demo §7)
- Demo notebook also documents **IoU selectors**, **image ranking**, **UMAP**, **scatter plots**, and **activation-density / cumulative conditional** charts

## Training

From the `QualityLens/` directory:

```bash
accelerate launch -m training.cli \
  --iqa-model arniqa-kadid \
  --layer-num 8 \
  --output-dir ./runs/exp0 \
  --sae-type sae \
  --n-epochs 20
```

Supported IQA models: `arniqa-kadid`, `maniqa`, `liqe`, `qalign`.

## Extensibility

Adding a new **IQA model** or **distortion metric** is straightforward: both sides use small registries and a shared base class.

| What | Where | How |
|---|---|---|
| IQA model (hook + preprocessing) | `training/iqa_backends/` | Subclass `BaseIqaBackend`, decorate with `@register_iqa_backend("name")`, import the module in `registry.py` |
| SAE architecture / loss / dataset | `training/models/`, `losses/`, `data/` | Same pattern: `@register_sae`, `@register_loss`, `@register_dataset` |
| Distortion metric | `analysis/metrics/` | Subclass `BaseDistortionMetric`, add to `METRIC_REGISTRY` — selectors and caches pick it up by name |

No changes to the training loop, dashboard, or demo wiring are required beyond registration.

## Analysis metrics

Post-training distortion metrics live under `analysis/metrics/` with a unified `BaseDistortionMetric` interface and `METRIC_REGISTRY` for lookup by name. New metrics plug in the same way as built-in correlation, MI, ROC-AUC, precision/recall, and IoU.
