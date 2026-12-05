# Model artifact setup

The API never downloads or fabricates model weights. Supply a real artifact obtained from the original notebook's training workflow.

## Required model

Place the HDF5 checkpoint at:

`artifacts/casting_product_detection.hdf5`

The checkpoint must use the original notebook architecture, accept `(300, 300, 1)` grayscale float32 input in `[0, 1]`, and emit one sigmoid output in `[0, 1]`. The output is interpreted as `P(OK)`.

Optional metadata can be placed at:

- `artifacts/class_names.json`
- `artifacts/model_metadata.json`

At present the application loads no metadata and uses the documented threshold `0.5`. Future metadata integration must not change the notebook's class mapping.

## Docker mount

`docker compose up --build` mounts `./artifacts` at `/app/artifacts` read-only. Do not copy the artifact into the Docker build context or commit it to Git.

Override paths with `MODEL_PATH` and `SHAP_BACKGROUND_PATH`.

## Missing artifact behavior

When the model file is missing:

- the API starts in development mode;
- `GET /health` returns `model_loaded: false`;
- `POST /predict` returns HTTP 503;
- `POST /explain` returns HTTP 503.

Set `STRICT_MODEL_STARTUP=true` when a deployment must refuse to start without the model.
