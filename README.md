# hiNiche

**Hierarchical contrastive learning for multi-scale spatial omics and niche discovery.**

hiNiche learns representations across **spots, cells, and cellular niches** to connect local molecular signals with tissue organization. It supports sequencing-based spatial transcriptomics and cell-resolved spatial omics, with workflows for both single-slice analysis and joint analysis across multiple slices.

![Overview of the hiNiche framework](assets/hiNiche-overview.png)

*hiNiche combines hierarchical graph learning with optional reference-guided expression modeling for multi-scale cell typing, clustering, and niche identification.*

[**Installation**](#installation) · [**Tutorial**](#tutorial)

## Overview

- **Multi-scale representations:** model spot → cell → niche hierarchies for high-resolution spatial transcriptomics, or cell → niche hierarchies for cell-resolved data.
- **Hierarchical contrastive learning:** learn from augmented graph views and cell/niche membership relationships.
- **Optional reference guidance:** incorporate gene-by-cell-type reference expression profiles through likelihood-based objectives.
- **Single- and multi-slice workflows:** construct graphs within each slice and train jointly across slices when using multiple samples.
- **Downstream analysis:** inspect cell-type predictions, cluster niche embeddings, visualize spatial patterns, and compare clusters with annotations where available.

## Installation

Run the commands below from the hiNiche project directory. The supplied environment files target **Linux with an NVIDIA GPU**; the main environment specifies **CUDA 13.2**.

### Step 1: StarDist

For nuclei segmentation in HDST preparation.

```bash
conda env create -f environment_stardist.yml
conda activate stardist
python -m ipykernel install --user --name stardist --display-name "StarDist"
```

Select the **StarDist** kernel for the nuclei segmentation notebook.

### Step 2: hiNiche

For reference preparation, training, and downstream analysis.

```bash
conda deactivate
conda env create -f environment.yml
conda activate hiNiche
python -m ipykernel install --user --name hiNiche --display-name "hiNiche"
jupyter lab
```

Select the **hiNiche** kernel for all remaining notebooks. Launch Jupyter from the project root so local modules can be imported.

## Tutorial

For the step-by-step tutorial, please refer to: [https://hiniche-docs.readthedocs.io/en/latest/](https://hiniche-docs.readthedocs.io/en/latest/)

## Inputs and outputs

| Workflow | Main inputs | Main outputs |
| --- | --- | --- |
| HDST | Counts, spatial coordinates, spot-to-cell assignments or segmentation masks, and optional reference profiles | Spot, cell, and niche embeddings; reference-guided type estimates; niche clusters and spatial visualizations |
| Cell-resolved spatial omics | AnnData expression/features, spatial coordinates, and slice labels for multi-slice analysis | Cell and niche embeddings, cluster assignments, and spatial visualizations |

Replace the example `DATA/...` paths with your own inputs. Raw counts used for expression likelihoods must be kept separate from normalized model features, with genes ordered consistently with the reference.

An existing checkpoint at `MODEL_SAVE_DIR` is loaded instead of retraining. Use a new checkpoint path or `MODEL_SAVE_DIR=None` for a fresh run. Without reference profiles, embedding dimensions do not represent named cell types.

## Code organization

| File | Purpose |
| --- | --- |
| `model.py` | Hierarchical encoders, graph augmentations, and loss functions |
| `train.py` | Training, block loading, and embedding generation |
| `utils.py` | Graph construction, hierarchical assignments, spatial blocks, and plotting |
| `qcmask.py` | Neighborhood-based background filtering |
| `config.py` | Color palettes for example datasets |
| `environment_stardist.yml` | StarDist / TensorFlow environment |
| `environment.yml` | Main hiNiche analysis environment |

Detailed code and saved example results are available in the [tutorial](https://hiniche-docs.readthedocs.io/en/latest/).
