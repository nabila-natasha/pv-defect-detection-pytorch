# PV Cell Defect Detection (PyTorch · ONNX · FastAPI · Docker · Kubernetes)

Deep-learning classifier that flags defective solar cells in electroluminescence (EL) images,
served as a containerised REST API.
Capstone 1 for [DataTalks.Club Machine Learning Zoomcamp 2026](https://github.com/DataTalksClub/machine-learning-zoomcamp).

**Stack:** PyTorch (ResNet18 transfer learning) · ONNX Runtime · FastAPI · Docker · Kubernetes (kind) · AWS Lambda (image tested locally) · Google Colab

---

## 1. Problem description

Solar modules are inspected with electroluminescence imaging: a camera shows cracks and inactive regions that
are invisible in normal light. Checking thousands of cells by eye is slow and subjective.

**Task:** given a 300×300 grayscale EL image of one solar cell, predict whether it is **functional** or **defective**.

**How it would be used:** a quality-control or maintenance team uploads cell images to the API. Cells predicted
defective are sent for human review, so staff look at a small fraction of cells instead of all of them.
Because a missed defect is costlier than a false alarm, the main metrics are **recall** and **precision**
for the defective class, not accuracy.

**Why classification:** the dataset labels are four expert confidence levels (0, 0.33, 0.67, 1), not a measured
quantity. Cells with level ≥ 0.67 are treated as *defective* (see [EDA](#3-exploratory-data-analysis)).

## 2. Dataset

[ELPV dataset](https://github.com/zae-bayern/elpv-dataset): 2,624 grayscale 300×300 cell images from 44 solar
modules, each with a defect probability and a cell type (mono- or polycrystalline).
Pinned to commit `93e82ae507c36b3f2c8227eade8b792fcbefcca6`.
Images are licensed **CC BY-NC-SA 4.0 (non-commercial)**, so they are downloaded by script and **not** stored
in this repository. Please cite:

- Buerhop-Lutz et al., *A Benchmark for Visual Identification of Defective Solar Cells in Electroluminescence Imagery*, EU PVSEC 2018.
- Deitsch et al., *Automatic classification of defective photovoltaic module cells in electroluminescence images*, Solar Energy 185, 2019.

## 3. Exploratory data analysis

Notebook: [`notebooks/01_eda_elpv.ipynb`](notebooks/01_eda_elpv.ipynb)

| Check | Result |
|---|---|
| Data quality | 2,624 images, no missing values, all 300×300 `uint8`, no exact duplicates |
| Label levels | 0: 1,508 · 0.33: 295 · 0.67: 106 · 1: 715 |
| Target (level ≥ 0.5) | 1,803 functional (68.7%) · 821 defective (31.3%) → **imbalanced** |
| Cell type | mono 1,074 (34.4% defective) · poly 1,550 (29.2% defective) |
| Pixel intensity | Defective cells are darker on average (mono 141 vs 164, poly 129 vs 158) but the distributions overlap heavily. Contrast (`std_px`) is almost identical between classes. |
| Sample images | Defects are local: thin dark cracks and dark inactive blotches. Poly cells look mottled even when functional, which makes them harder. Some level-0.67 cells look almost clean (ambiguous labels). |
| Average image per class | Nearly identical across classes, so the signal is local, not global brightness. This motivates a CNN. |

**Decisions taken from the EDA**

- Class-weighted loss and PR-AUC / precision / recall instead of accuracy.
- Augmentation: random horizontal and vertical flips (label-preserving) plus mild ±20% brightness change.
- Split 70 / 15 / 15 (train 1,836 · val 394 · test 394), stratified by label level × cell type, seed 42 (`splits.csv`).
  Test is used once, at the end.

## 4. Model training and tuning

Notebook: [`notebooks/02_train.ipynb`](notebooks/02_train.ipynb) (run on Google Colab, T4 GPU).

Three models were compared (a small CNN from scratch, pretrained ResNet18, pretrained EfficientNet-B0),
two learning rates, then dropout and augmentation were tuned on the best model.
All runs use AdamW, class-weighted binary cross-entropy, early stopping on validation PR-AUC (patience 5) and seed 42.

| Model | Learning rate | Dropout | Augmentation | Best epoch | Val PR-AUC |
|---|---|---|---|---|---|
| **ResNet18** | **1e-4** | **0.5** | **yes** | 9 | **0.913** |
| ResNet18 | 1e-4 | 0.2 | yes | 8 | 0.908 |
| EfficientNet-B0 | 1e-3 | 0.2 | yes | 17 | 0.907 |
| EfficientNet-B0 | 1e-4 | 0.2 | yes | 16 | 0.900 |
| ResNet18 | 1e-4 | 0.0 | yes | 13 | 0.895 |
| ResNet18 | 1e-4 | 0.2 | no | 8 | 0.882 |
| ResNet18 | 1e-3 | 0.2 | yes | 6 | 0.863 |
| Small CNN | 1e-4 | 0.2 | yes | 10 | 0.787 |
| Small CNN | 1e-3 | 0.2 | yes | 6 | 0.756 |

(Chance level for PR-AUC is the defect rate, about 0.31.)

**Test results of the notebook run** (ResNet18, threshold 0.659 chosen on the validation set to maximise F1):

| PR-AUC | Precision | Recall | F1 |
|---|---|---|---|
| 0.873 | 0.858 | 0.734 | 0.791 |

Confusion matrix on the 394 test cells: TN 255 · FP 15 · FN 33 · TP 91.

The table below and the per-level breakdown come from this notebook run. The final deployed model (retrained with `train.py`) is reported further down.

Share of test cells flagged as defective, by original label level:

| Label level | mono | poly |
|---|---|---|
| 0 (functional) | 2% | 4% |
| 0.33 | 18% | 15% |
| 0.67 | 11% | 29% |
| 1 (defective) | 83% | 80% |

**Reading the results**

- Pretrained models clearly beat the small CNN; augmentation helped (0.908 → 0.882 without it) and dropout 0.5 was marginally best.
- The top four runs differ by about 0.01 PR-AUC with a single seed and 123 defective validation cells, so they are **not
  reliably different**. ResNet18 was chosen because it is the best and also the fastest.
- Test PR-AUC is lower than validation in both runs (notebook 0.873 vs 0.913; final model 0.882 vs 0.911). This is expected, because the model and settings were selected on validation.
- Almost all clear defects (level 1) are found, but the ambiguous **level-0.67 cells are mostly missed**. Recall could be raised
  by lowering the threshold, at the cost of more false alarms.

**Final model:** `train.py` retrains this configuration, exports it to ONNX and writes `models/metrics.json`.
Numbers can differ slightly from the notebook because GPU training is not bit-for-bit deterministic.

**Final model trained with `train.py`** (values from `models/metrics.json`):

| Val PR-AUC | Test PR-AUC | Precision | Recall | F1 | Threshold |
|---|---|---|---|---|---|
| 0.911 | 0.882 | 0.848 | 0.766 | 0.805 | 0.573 |

Best epoch 17. Confusion matrix on the 394 test cells: TN 253 · FP 17 · FN 29 · TP 95.
This is the model in `models/model.onnx` that the API, the Docker image and the Kubernetes deployment serve.
The notebook and `train.py` runs differ by about 0.01 PR-AUC, which is within the run-to-run noise noted above.

## 5. Project structure

```
.
├── README.md
├── notebooks/
│   ├── 01_eda_elpv.ipynb      # EDA + creates splits.csv
│   └── 02_train.ipynb         # model comparison and tuning (Colab GPU)
├── train.py                   # final training + ONNX export (notebook → script)
├── predict.py                 # FastAPI service (ONNX Runtime)
├── test.py                    # sends sample images to a running service
├── download_data.sh           # downloads the pinned dataset
├── splits.csv                 # fixed train/val/test split (seed 42)
├── models/                    # model.onnx, metadata.json, metrics.json
├── requirements.txt           # serving dependencies (used by Docker)
├── requirements-train.txt     # training dependencies
├── Dockerfile                 # image for local Docker and Kubernetes
├── Dockerfile.lambda          # image for AWS Lambda
├── lambda_handler.py          # Lambda entry point (Mangum wraps the FastAPI app)
├── requirements-lambda.txt
├── test_lambda_local.py       # tests the Lambda image locally
├── k8s/                       # deployment.yaml, service.yaml
├── deploy/aws_lambda.md       # optional AWS Lambda deployment steps (not run)
└── images/                    # screenshots for this README
```

## 6. Reproducibility

Everything below uses free tools. Nothing needs to be installed on a local machine.

```bash
git clone https://github.com/nabila-natasha/pv-defect-detection-pytorch.git
cd pv-defect-detection-pytorch
bash download_data.sh            # dataset at the pinned commit -> ./elpv-dataset
```

The split is fixed in `splits.csv` (seed 42), and the data version is pinned, so every run uses the same data.

### Quick start: run the project end to end

The trained model (`models/model.onnx`) and `splits.csv` are committed, so you can run the API without retraining.
Steps 1 to 3 need only Python 3.12. Step 4 needs Docker, and step 5 needs Docker, `kind` and `kubectl`
(a GitHub Codespace has all three).

```bash
# 1. Install the serving dependencies
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Download the dataset (needed only for test.py, which sends three sample images)
bash download_data.sh

# 3. Run the API, then in a second terminal test it
uvicorn predict:app --port 8080
python test.py                                   # prints /health and three predictions
# interactive docs: http://localhost:8080/docs

# 4. Docker
docker build -t pv-defect-api:v1 .
docker run --rm -p 8080:8080 pv-defect-api:v1    # then: python test.py

# 5. Kubernetes (kind)
kind create cluster --name pv-defect-cluster
kind load docker-image pv-defect-api:v1 --name pv-defect-cluster
kubectl apply -f k8s/
kubectl port-forward svc/pv-defect 8080:80       # then: python test.py
```

To retrain the model instead (GPU recommended, for example a free Colab T4):

```bash
pip install -r requirements-train.txt
python train.py                                  # writes models/model.onnx, metadata.json, metrics.json
```

The EDA and the model comparison are in `notebooks/`. Run `01_eda_elpv.ipynb` first, because it creates `splits.csv`.
The Lambda steps are in [Section 12](#12-optional-extra-aws-lambda-image).

### Running the notebooks without Google Colab

The notebooks were written on Colab but do not depend on it. They detect Colab automatically, and anywhere else they
work from the repo root. The only extra requirement is `git`, which they use to fetch the dataset at the pinned commit.

```bash
pip install -r requirements-train.txt
cd notebooks
jupyter lab                      # or open the notebooks in VS Code
```

1. Run `01_eda_elpv.ipynb` (CPU is enough). It clones the dataset and rewrites `splits.csv`.
2. Run `02_train.ipynb`. On a machine without a GPU, first set `QUICK = True` in the settings cell. That runs a
   1-epoch smoke test that works on CPU. With `QUICK = False` (the saved setting) it runs the full comparison of
   nine runs, which needs a GPU such as the free Colab T4.
3. On Colab, intermediate files are saved to your Google Drive folder `MyDrive/pv-defect`, so run notebook 01 before notebook 02.

Both notebooks were also run end to end in quick mode on a CPU machine outside Colab.

## 7. Dependencies and environment

| Purpose | File | Notes |
|---|---|---|
| Serving (API, Docker) | `requirements.txt` | pinned versions, no PyTorch needed |
| Training | `requirements-train.txt` | Colab already includes most packages |

Create and activate a virtual environment for the API (Python 3.12 or newer):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For training, use a GPU runtime (for example the free Google Colab T4):

```bash
pip install -r requirements-train.txt    # on Colab only the missing ones: pip install onnx onnxruntime
```

## 8. Training script (notebook → script)

`train.py` reproduces the best configuration from the notebook and exports the model.

```bash
python train.py --quick     # 1-epoch smoke test on a tiny subset (works on CPU; scores are meaningless)
python train.py             # full run, about 2 minutes on a Colab T4
```

Options: `--model {small_cnn,resnet18,efficientnet_b0}`, `--lr`, `--dropout`, `--epochs`, `--patience`, `--seed`.
Outputs in `models/`:

| File | Content |
|---|---|
| `model.onnx` | model with preprocessing built in: raw grayscale pixels (0–255) in, defect probability out |
| `metadata.json` | input size, decision threshold, dataset commit, seed |
| `metrics.json` | validation and test metrics |

The script also checks that the ONNX output matches PyTorch (difference < 1e-4).

## 9. Model deployment (FastAPI)

```bash
uvicorn predict:app --host 0.0.0.0 --port 8080
```

| Endpoint | Description |
|---|---|
| `GET /health` | service status, model name and threshold |
| `POST /predict` | multipart upload of an image file → JSON |
| `GET /docs` | interactive Swagger UI |

```bash
curl -F "file=@elpv-dataset/src/elpv_dataset/data/images/cell0001.png" http://localhost:8080/predict
# {"defect_probability": ..., "prediction": "defective", "threshold": ...}
python test.py            # sends three sample cells
```

Invalid uploads return HTTP 400.

![Swagger UI of the running API](images/01_api_local.png)

## 10. Containerization (Docker)

```bash
docker build -t pv-defect-api:v1 .
docker run --rm -p 8080:8080 pv-defect-api:v1
python test.py
```

The image uses `python:3.12-slim`, the pinned `requirements.txt`, `predict.py` and the `models/` folder
(about 150 MB compressed).

![Docker images and container test](images/02_docker.png)

## 11. Kubernetes (local `kind` cluster)

A local [kind](https://kind.sigs.k8s.io/) cluster runs inside the GitHub Codespace.

```bash
kind create cluster --name pv-defect-cluster
kind load docker-image pv-defect-api:v1 --name pv-defect-cluster
kubectl apply -f k8s/
kubectl get pods,svc
kubectl port-forward svc/pv-defect 8080:80
python test.py
```

`k8s/deployment.yaml` runs 2 replicas of `pv-defect-api:v1` with a readiness probe on `/health` and CPU/memory
requests and limits. `k8s/service.yaml` exposes them inside the cluster on port 80 (container port 8080).

![Pods and service](images/03_kind_pods.png)
![Test call through the Service](images/04_kind_test.png)

## 12. Optional extra: AWS Lambda image

The same FastAPI app is packaged as a Lambda container image. [Mangum](https://github.com/Kludex/mangum) translates
Lambda Function URL events into ASGI requests (`lambda_handler.py`), so `predict.py` is reused unchanged.

Files: `Dockerfile.lambda`, `lambda_handler.py`, `requirements-lambda.txt`, `test_lambda_local.py`,
and the step-by-step guide in [`deploy/aws_lambda.md`](deploy/aws_lambda.md).

**Tested locally with the Lambda runtime emulator** (the image runs the real Lambda runtime on my machine):

```bash
docker build --platform linux/amd64 --provenance=false -f Dockerfile.lambda -t pv-defect-lambda:latest .
docker run --rm -p 9000:8080 pv-defect-lambda:latest
python test_lambda_local.py
```

`/health` returns 200, `/predict` returns 200 with a prediction, and a non-image upload returns 400.

![Lambda image tested locally](images/05_lambda_local.png)

**Not deployed to AWS.** The cloud-style deployment for this project is the Kubernetes cluster in
[Section 11](#11-kubernetes-local-kind-cluster). The Lambda image is an optional extra. `deploy/aws_lambda.md` lists the
steps to push it to Amazon ECR and expose it with a Function URL, but I did not run them.

## Evaluation criteria checklist

Course rubric items (maximum points as listed on the course page) and where to find each in this repo:

| Criterion | Where | Status |
|---|---|---|
| Problem description (2) | [Section 1](#1-problem-description) | ✅ |
| EDA (2) | [Section 3](#3-exploratory-data-analysis), `notebooks/01_eda_elpv.ipynb` | ✅ |
| Model training (3) | [Section 4](#4-model-training-and-tuning): 3 architectures, learning rate, dropout, augmentation tuned | ✅ |
| Notebook → script (1) | `train.py` ([Section 8](#8-training-script-notebook--script)) | ✅ |
| Reproducibility (1) | `download_data.sh`, pinned commit, `splits.csv`, seed, [Section 6](#6-reproducibility) | ✅ |
| Model deployment (1) | `predict.py` ([Section 9](#9-model-deployment-fastapi)) | ✅ tested locally |
| Dependency management (2) | `requirements*.txt`, [Section 7](#7-dependencies-and-environment) | ✅ |
| Containerization (2) | `Dockerfile`, [Section 10](#10-containerization-docker) | ✅ |
| Cloud deployment (2) | [Section 11](#11-kubernetes-local-kind-cluster), [Section 12](#12-optional-extra-aws-lambda-image) | ✅ Kubernetes (kind) with screenshots; Lambda image also tested locally |

## Limitations

- **Possible data leakage:** cells come from 44 modules, but the labels have no module ID, so cells from the same module can
  appear in train and test. Scores are probably somewhat optimistic.
- **Brightness shortcut:** defective cells are darker on average, so the model may partly use brightness. Grad-CAM heatmaps
  would help check this (not done yet).
- **Ambiguous labels:** level-0.67 cells are rare (106) and often missed.
- **Small data, one seed:** differences of about 0.01 PR-AUC between runs should not be over-interpreted.
- **Licence:** the dataset is non-commercial (CC BY-NC-SA 4.0), so this project and the trained model are for education only.