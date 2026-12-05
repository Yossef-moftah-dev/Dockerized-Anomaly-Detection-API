# Dockerized Industrial Anomaly Detection API

A FastAPI service for binary casting-product defect detection using the TensorFlow/Keras CNN and SHAP workflow specified by [the original Kaggle notebook](notebooks/model-explainability-in-industrial-image-detection.ipynb).

## Project status

The software implementation is complete, but **real trained model weights and a training-only SHAP background are not bundled**. The API therefore starts in a degraded development state until artifacts are provided.

Missing real artifacts:

- `artifacts/casting_product_detection.hdf5`
- `artifacts/shap_background.npy`

Optional metadata files are not supplied:

- `artifacts/class_names.json`
- `artifacts/model_metadata.json`

## Model specification

The original architecture is preserved exactly:

1. Conv2D 16 filters, 7x7, stride 2, ReLU, same padding.
2. MaxPooling2D 2x2, stride 2.
3. Conv2D 32 filters, 3x3, stride 1, ReLU, same padding.
4. MaxPooling2D 2x2, stride 2.
5. Conv2D 64 filters, 3x3, stride 1, ReLU, same padding.
6. MaxPooling2D 2x2, stride 2.
7. Flatten.
8. Dense 224, ReLU.
9. Dropout 0.2.
10. Dense 1, sigmoid.

Input: 300x300, grayscale, one channel. Preprocessing: decode JPG/PNG, convert to grayscale, resize to 300x300 with bilinear interpolation, and divide by 255.

Class mapping:

- sigmoid output = `P(OK)`
- `P(Defective)` = `1 - P(OK)`
- `P(OK) >= 0.5` => `OK`
- otherwise => `Defective`

## API endpoints

### `GET /health`

Loaded model:

```json
{"status": "healthy", "model_loaded": true}
```

Missing model:

```json
{"status": "degraded", "model_loaded": false}
```

### `POST /predict`

Accepts a JPG or PNG multipart upload named `file`.

```json
{
  "label": "Defective",
  "confidence": 0.97,
  "probability_defective": 0.97,
  "probability_ok": 0.03
}
```

### `POST /explain`

Returns the prediction plus a SHAP DeepExplainer method name and a base64-encoded PNG heatmap. It requires a real model and a training-only NumPy background shaped `(N, 300, 300, 1)`.

## Run with Docker

```bash
docker compose up --build
```

Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)

Docker Compose mounts `./artifacts` read-only at `/app/artifacts`. No model, dataset, or SHAP background is copied into the image.

To require the model at startup:

```bash
STRICT_MODEL_STARTUP=true docker compose up --build
```

Set `STRICT_MODEL_STARTUP=true` in the Compose environment or `.env`. Default behavior is degraded startup for development.

## Fetch or supply real artifacts

See [docs/model-artifact-setup.md](docs/model-artifact-setup.md).

Run `python fetcher.py` to download the notebook's `casting_product_detection.hdf5` model and `class_names.json` into `artifacts/`. Place the deterministic training-only background at `artifacts/shap_background.npy`.

The background must contain finite numeric values with shape `(N, 300, 300, 1)`. It must not be built from uploaded prediction images or from validation/test images.

## Missing-model behavior

Without weights:

- the process starts;
- `/health` reports a degraded status;
- `/predict` returns HTTP 503;
- `/explain` returns HTTP 503.

No endpoint invents or simulates real predictions.

## Example requests

```bash
curl -s http://localhost:8000/health

curl -X POST \
  -F "file=@/path/to/sample.png" \
  http://localhost:8000/predict

curl -X POST \
  -F "file=@/path/to/sample.jpg" \
  http://localhost:8000/explain
```

## Testing

Tests use mock models and deterministic controlled SHAP fixtures only:

```bash
pytest -q
```

Mock tests cover API contracts and preprocessing. Real model integration tests are explicitly skipped until genuine weights are supplied.

## CPU benchmarking

No benchmark is claimed until a genuine checkpoint is supplied and measured. Run the repository benchmark script on the real checkpoint:

```bash
MODEL_PATH=/app/artifacts/casting_product_detection.hdf5 python scripts/benchmark.py
```

The script uses the real loaded checkpoint, warm-up calls, and repeated 300x300 grayscale zero-valued input batches. It reports CPU model, logical core count, Python/TensorFlow versions, median latency, and p95 latency. It does not claim a 4-core result or a sub-second target unless the actual host measurement passes.

## SHAP

`/explain` uses `shap.DeepExplainer`. SHAP is intentionally separate from ordinary prediction latency and returns HTTP 503 when the real training-only background or compatible runtime is unavailable.

## Known limitations

- Training is intentionally skipped.
- Real model weights are not committed; they can be fetched locally using `fetcher.py`.
- No real predictions or model benchmark numbers are claimed.
- Real SHAP outputs depend on a compatible TensorFlow/Keras runtime and genuine background data.
- The notebook's original SHAP setup used `train_sample[0]` as background; this implementation requires and validates a full batched training-only background and never substitutes uploads.