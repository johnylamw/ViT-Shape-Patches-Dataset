# Controlled Dataset

Generates a simple image dataset of black shapes placed in controlled patch-grid quadrants (top-left, top-right, bottom-left, bottom-right) accompanying the blog post at [INSRET BLOG HERE]

Current configuration tests standard ViTs's 16x16 patch sizes under 256x256 images.

## Generate Dataset

Project was managed using the uv package manager
https://docs.astral.sh/uv/
```bash
uv sync
uv run python generate_dataset.py
```

The dataset is written to:
```text
dataset/
```

Which includes

- `train/`
- `test_train_quadrant/`
- `test_out_of_train_quadrant/`
- csv containing labels for each dataset split
