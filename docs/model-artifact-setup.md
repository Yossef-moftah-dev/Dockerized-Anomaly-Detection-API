# Model artifact setup

The API never downloads or fabricates model weights. To fetch the model artifacts from the pinned Kaggle notebook output, run:

```bash
python fetcher.py
```

The fetcher downloads `casting_product_detection.hdf5` and `class_names.json` from notebook script version `378330198` into `artifacts/`. Kaggle access to the notebook output must be available. The fetcher fails clearly if an output is missing; it does not generate class metadata or model weights.

## Required model

Place the HDF5 checkpoint at:

`artifacts/casting_product_detection.hdf5`

The checkpoint must use the original notebook architecture, accept `(300, 300, 1)` grayscale float32 input in `[0, 1]`, and emit one sigmoid output in `[0, 1]`. The output is interpreted as `P(OK)`.

The fetcher also saves the notebook's class names JSON at:

- `artifacts/class_names.json`

Optional application metadata can be placed at:

- `artifacts/model_metadata.json`

At present the application loads no metadata and uses the documented threshold `0.5`. Future metadata integration must not change the notebook's class mapping.

## Docker mount

`docker compose up --build` mounts `./artifacts` at `/app/artifacts` read-only. Downloaded artifacts are local-only; do not copy them into the Docker build context or commit them to Git.

Override paths with `MODEL_PATH` and `SHAP_BACKGROUND_PATH`.

## Missing artifact behavior

When the model file is missing:

- the API starts in development mode;
- `GET /health` returns `model_loaded: false`;
- `POST /predict` returns HTTP 503;
- `POST /explain` returns HTTP 503.

Set `STRICT_MODEL_STARTUP=true` when a deployment must refuse to start without the model.
