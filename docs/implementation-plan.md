# Machine Learning and Deployment Implementation Plan

## Goal and working constraints

This project is an educational exercise in reproducing and improving the workflow in [`notebooks/model-explainability-in-industrial-image-detection.ipynb`](../notebooks/model-explainability-in-industrial-image-detection.ipynb), then serving the resulting model. Keep the faithful reproduction separate from later improvements so it is always clear which results follow the original notebook and which come from a more reliable evaluation process.

Work in small, reviewable steps. Use GitHub Codespaces Free and GitHub Copilot Free for lightweight development and tests. Use Kaggle Notebooks for model training and other intensive computation. Keep the dataset, model weights, and generated dataset-derived artifacts private and outside Git unless distribution rights are established. Keep these files outside the source tree (for example, in Kaggle storage or a local ignored artifact directory). Do not add dependencies unless a planned phase needs them; check the existing environment first.

The scope of this plan is documentation only: it does not edit the original notebook, start training, download data, or create model weights. This project is for personal educational use, not commercial or production inspection.

## PHASE 1: Original notebook reproduction

**Purpose for a beginner:** Rebuild the notebook's baseline as written before changing anything. This gives us a reference point for understanding what the original preprocessing, training, and explanations actually do.

### Work

- Treat the existing notebook as a read-only technical reference. Implement a separate reproduction rather than modifying it.
- Use the same binary labels and mapping: `def_front` → `0` (defect), `ok_front` → `1` (OK).
- Preserve the model input shape and image handling: resize to 300 × 300, load as grayscale (one channel), convert pixel values to floats in the 0–1 range by dividing by 255.
- Preserve the notebook's training-time `ImageDataGenerator` settings: `zoom_range=0.1` and `brightness_range=[0.9, 1.0]`, in addition to rescaling. Preserve the batch size of 32 and shuffled training batches.
- Reproduce the CNN architecture exactly:
  1. `Conv2D(16, 7×7, stride 2, ReLU, same)` → `MaxPooling2D(2×2, stride 2)`
  2. `Conv2D(32, 3×3, stride 1, ReLU, same)` → `MaxPooling2D(2×2, stride 2)`
  3. `Conv2D(64, 3×3, stride 1, ReLU, same)` → `MaxPooling2D(2×2, stride 2)`
  4. `Flatten` → `Dense(224, ReLU)` → `Dropout(0.2)` → `Dense(1, sigmoid)`
- Preserve the original training method: binary cross-entropy, Adam, accuracy, up to 20 epochs, early stopping on `val_loss` with patience 2, and a best-only checkpoint monitored on `val_loss`.
- Preserve the notebook's original evaluation setup in this reproduction: it supplies the `test` directory as validation data and later computes predictions, a confusion matrix, and a classification report from that same directory.
- Preserve the original behavior that evaluates the in-memory model after epoch 16. Even if the best-only checkpoint was saved at epoch 14, epoch 16 is the final model state in memory and is therefore the model used for the reported Phase 1 predictions; the saved checkpoint is a separate artifact and must not be silently substituted for that in-memory model.
- Record environment and dependency versions needed to interpret a reproduction. Prefer the already available TensorFlow/Keras environment rather than installing a broad stack preemptively.

### Original evaluation limitations to explain

- **The test set is not an untouched test set in this workflow.** It is used to monitor validation loss, stop training, and select the checkpoint, then used again to report final metrics. Those reported metrics therefore are not an independent estimate of generalization.
- **Evaluation preprocessing is stochastic.** The notebook creates one generator with random zoom and brightness transforms and uses it for both training and test. As a result, test images can be randomly altered during evaluation, and repeated evaluations need not use the same transformed inputs.
- **The single accuracy metric is incomplete.** Defect misses and false alarms have different meanings. The notebook also reports a confusion matrix and precision/recall/F1; retain those when comparing results, and interpret them in light of the non-independent, augmented test evaluation.
- **The notebook's SHAP setup samples 3,000 training paths but passes only `train_sample[0]` to `DeepExplainer`.** Thus the explainer gets one image as its background, not the 3,000 sampled images. Document this faithfully, then correct the background selection in Phase 3.
- These are limitations of the original educational workflow, not reasons to silently alter its reproduction. Keep baseline numbers and improved-evaluation numbers clearly labeled and separate.

### Completion check

The reproduction uses the original architecture, preprocessing, training settings, and evaluation flow; its outputs can be compared with the notebook, and its report explicitly describes the limitations above. Do not claim matching metrics unless the same data, split, framework behavior, and random conditions were actually used.

## PHASE 2: Improved model training

**Purpose for a beginner:** Learn how to measure model performance fairly. Training needs data to learn from, validation data to make training decisions, and test data that is kept aside until those decisions are finished.

### Work

- Leave the provided `test` partition untouched during training and model selection. Create a reproducible, stratified training/validation split from the original `train` partition so both classes are represented in each subset. Record the split seed and resulting counts. Do not move or duplicate dataset files into Git.
- Apply random zoom/brightness augmentation only to training batches. For validation and final test evaluation, use deterministic preprocessing only: grayscale, resize to 300 × 300, and divide by 255. Keep class mapping, shape, and normalization identical in all stages.
- Preserve the notebook's CNN architecture for this phase too, so differences in reported results are attributable to the improved data/evaluation workflow rather than an architecture substitution.
- Seed Python, NumPy, TensorFlow/Keras, and data-loader shuffling. Enable deterministic TensorFlow operations where supported and document framework, device, and version details; exact reproducibility can still vary across hardware and library versions.
- Train using the training partition and validate using only the new validation subset. Keep early stopping and checkpoint selection tied to validation loss.
- Configure the checkpoint to save the best validation-loss model to an artifact location outside tracked source files. After training, explicitly reload that checkpoint before validation/final evaluation and inference. Save a small metadata record alongside it (input size, grayscale mode, normalization, class mapping, threshold, and relevant library versions); keep both model and metadata out of the source tree.
- Treat the sigmoid value as P(OK), because the positive class is `OK=1`: P(Defective) = 1 - P(OK). Define a classification threshold `tau` and predict OK when P(OK) >= `tau`, otherwise predict Defective; choose and freeze `tau` from validation data only (unless the plan intentionally defaults to `tau=0.5`) and record it with the checkpoint metadata.
- Use validation results to make any training or threshold choices. Evaluate the untouched test set once after those choices are fixed. Report confusion matrix, per-class precision/recall/F1, and accuracy; include the classification threshold and class order.
- Run this computationally intensive work in Kaggle, not in a Free Codespace. Transfer only the required model artifact and metadata when a later local inference step needs them; the plan does not require downloading them now.

### Completion check

The training/validation split is reproducible, evaluation preprocessing is deterministic, the test partition did not influence training or checkpoint/threshold selection, and the reported final metrics come from the reloaded best checkpoint on the untouched test data.

## PHASE 3: Explainable AI

**Purpose for a beginner:** A prediction says what the model decided; an explanation helps inspect which image regions influenced that decision. These visualizations are diagnostic aids, not proof that the model understands a physical defect.

### Work

- First reproduce the notebook's use of `shap.DeepExplainer` with the Phase 1 model and compatible input/output conventions. Note any SHAP/TensorFlow version incompatibility rather than silently switching to a different explanation method.
- Correct the background dataset for the improved workflow: choose a modest, representative sample from the training partition only, after the same deterministic preprocessing. Do not use validation or test images as the background. Explain that the background represents the reference distribution against which SHAP values are calculated.
- Pass the selected images as one batched background tensor. Unlike the original code, do not load thousands of images only to pass a single one. Begin with a small configurable sample (for example, a few dozen images), check memory and runtime, and increase only if useful and affordable.
- Explain the sigmoid output and label mapping when interpreting explanations: output near 1 corresponds to OK (`1`), and output near 0 corresponds to defect (`0`). Identify which output/class is being explained, particularly when SHAP returns class/output dimensions that vary by library version.
- Generate readable heatmaps/overlays for selected correct and incorrect predictions. Show the original grayscale image beside the explanation, use a consistent color scale, include the true label and predicted class/probability, and save generated images as external artifacts rather than committing datasets or bulk outputs.
- Explain computational cost: DeepExplainer performs gradient-based attribution relative to the background, and work/memory grow with background size, image dimensions, and number of images explained. Run larger explanation batches in Kaggle; keep interactive local examples small and process them in bounded batches.
- Record the method and parameters with generated visualizations. Do not interpret highlighted pixels as causal evidence or as a substitute for inspecting model errors and data quality.

### Completion check

DeepExplainer runs on the trained model with the expected input shape, uses a documented training-only background batch, and produces correctly aligned and labeled visualizations for a small test selection. Verify output shapes and numerical finiteness before plotting.

## PHASE 4: Model deployment

**Purpose for a beginner:** Turn a trained model into a service that another program can call. Keeping image preprocessing in one inference module helps ensure API predictions use the same transformation as training and evaluation.

### Work

- Create a clean inference module separate from training code. It should load the externally supplied best checkpoint once, expose a prediction function, and centralize the required grayscale conversion, 300 × 300 resize, normalization, and output-to-label mapping. Do not include training or dataset-loading behavior in the API process.
- Implement a small FastAPI application:
  - `GET /health` reports whether the service and model are ready.
  - `POST /predict` accepts one image and returns a clearly named probability, predicted class, and label mapping. The sigmoid output is P(OK), P(Defective) = 1 - P(OK), and the deployed classification threshold `tau` predicts OK when P(OK) >= `tau` and Defective otherwise.
  - `POST /explain` is a required final project endpoint for bounded, explicitly requested explanations. It may be deferred during the initial API implementation, but it must be completed and validated in the final project. If SHAP/TensorFlow runtime support is unavailable, document and test a clear explicit error rather than silently omitting the endpoint.
- Validate uploaded files before inference: enforce an allowed image format and configured size limit, reject empty/corrupt or undecodable input with a clear client error, and handle grayscale/RGB inputs consistently. Avoid returning internal paths or stack traces to API clients.
- Keep the model artifact separate from source code. Load it from a documented runtime path or read-only mounted artifact directory; fail clearly at startup if it is missing or incompatible. Do not put datasets or model weights in the Docker build context or image.
- Package the service in Docker with only the runtime dependencies it needs. Keep the image configuration minimal and reproducible, and document how to provide the model artifact at runtime. Build/test in Codespaces only if resources permit; training remains a Kaggle task.
- Expose only the routes needed for this educational demo. Treat the required `/explain` endpoint as a potentially slow endpoint and bound input/background sizes.

### Completion check

The service starts when a valid artifact is provided, exposes documented health and prediction behavior, rejects invalid uploads clearly, uses the shared deterministic preprocessing path, and does not bundle datasets or model weights into source or the image.

## PHASE 5: Testing and optimization

**Purpose for a beginner:** Tests catch mistakes at the boundaries between data, model, and API. Benchmarking provides evidence about CPU speed before making changes that might alter predictions.

### Work

- **Prediction correctness:** Use a small set of known, preprocessed images to compare inference-module results with direct model predictions from the same checkpoint. Check output shape, finite probabilities in `[0, 1]`, label mapping, threshold behavior, and deterministic repeated predictions.
- **Image validation:** Test a valid grayscale image, a valid RGB image, an unsupported format, an empty upload, corrupt image bytes, and an image over the configured size limit. Confirm invalid cases return the expected client error and never reach model prediction.
- **Explanation output:** Test that the optional explanation path returns a finite attribution array with spatial dimensions aligned to the input, plus a renderable heatmap/overlay. Cover unsupported SHAP/runtime combinations with a clear error rather than a misleading successful response.
- **CPU benchmark:** Benchmark the same checkpoint and preprocessing path on CPU with fixed representative inputs. Run warm-up calls, then multiple timed predictions; report hardware/runtime, sample count, and median and tail latency (for example, p50 and p95). Separate model time from image decode/resize and API overhead where practical.
- Optimize only after recording the baseline. Prefer low-risk changes such as avoiding repeated model loading and unnecessary preprocessing copies. Re-run correctness checks after each optimization and do not trade away the preserved architecture or silently change preprocessing.
- Keep tests and benchmarks small enough for a Free Codespace; use Kaggle only when a computation exceeds local resource limits. Do not install dependencies unrelated to the tested feature.

### Completion check

Prediction and input-validation tests pass, explanation output is checked when supported, and CPU performance is reported with a repeatable method. Any optimization preserves predictions and passes the same tests.

## Recommended order of work

Complete and document Phase 1 before Phase 2, so the baseline remains distinguishable from the improved evaluation. Then train and save the improved checkpoint in Kaggle (Phase 2), explain that model (Phase 3), build its inference service (Phase 4), and finish with integration tests and CPU measurements (Phase 5). Keep notebooks, datasets, model artifacts, and generated explanations in their appropriate locations; only source, tests, and concise documentation belong in the repository.
