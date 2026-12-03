# Predictive Maintenance & Sensor Reliability ML System

A machine learning research portfolio project predicting remaining useful life (RUL) of simulated turbofan engines and evaluating robustness to missing and biased sensor readings. This is a benchmark prototype, not an operational aircraft safety system.

## Highlights

- Nine model configurations, evaluated on the official NASA C-MAPSS FD001 test set (100 independent engines).
- Validation-selected augmented LSTM: **16.67 RMSE and 11.88 MAE** in operating cycles.
- Compared with the standard LSTM, augmentation reduced RMSE by **34.55% under sensor dropout** and **34.44% under sensor bias**.
- Eight automated tests passed; 2,700 endpoint predictions checked against reloaded model artifacts.
- FastAPI inference, missing-data review gate, SHAP explainability and reproducible training.

## Benchmark results

| Model | Clean RMSE | Dropout RMSE | Bias RMSE |
|---|---:|---:|---:|
| Mean | 42.98 | 42.98 | 42.98 |
| Ridge | 18.75 | 24.49 | 20.37 |
| HistGradientBoosting | 17.67 | 23.03 | 19.84 |
| CNN | 19.52 | 31.32 | 33.33 |
| Augmented CNN | 19.80 | 19.59 | 20.85 |
| XGBoost | 17.33 | 23.42 | 18.93 |
| Augmented XGBoost | 17.02 | 19.05 | 17.15 |
| LSTM | 18.31 | 28.84 | 29.38 |
| Augmented LSTM (validation-selected) | **16.67** | **18.88** | 19.26 |

Units: operating cycles, lower is better. All rows use uncapped test targets. Augmented XGBoost has a lower average test RMSE across scenarios, but model selection was locked using validation performance before test evaluation.

Recorded evidence: [test metrics](benchmark/fd001/test_metrics.csv), [paired engine bootstrap](benchmark/fd001/paired_bootstrap.csv), [verification audit](benchmark/fd001/audit.json), [training log](benchmark/fd001/training.log), [test log](benchmark/fd001/tests.log).

These are original recorded FD001 run outputs. This source repository includes the benchmark summaries and verification code; the raw dataset, original binary model weights, per-engine prediction export and generated plots are not bundled in Git. Running the pipeline regenerates them.

## Architecture

```mermaid
flowchart TD
    A[NASA C-MAPSS FD001] --> B[75 training / 25 validation engines]
    A --> C[100 held-out test engines]
    B --> D[Train-only scaling and constant-channel filtering]
    D --> E[20-cycle windows and corruption augmentation]
    E --> F[Classical ML / XGBoost]
    E --> G[PyTorch CNN / Keras LSTM]
    F --> H[Validation-only model selection]
    G --> H
    H --> I[Fixed models and test metrics]
    C --> I
    I --> J[Model artifacts / FastAPI]
    F --> K[SHAP validation explainability]
```

## Models and stack

Python, NumPy, Pandas, scikit-learn, XGBoost, PyTorch, Keras, SHAP, Matplotlib, Seaborn, FastAPI, pytest, joblib. Native TensorFlow and MLflow support are implemented, and a Docker recipe is provided. The recorded official-data experiment ran Keras with its PyTorch backend and tracking disabled; native TensorFlow, MLflow and Docker execution remain unverified.

## Methodology

FD001 contains 100 training and 100 official test engines. Split training engines (75/25) before constructing causal 20-cycle windows. Early windows are edge-padded. Fit median and standard deviation only on training windows, remove six constant channels and add missing-value indicators to the 15 active sensors. Training and validation RUL targets and predictions are capped at 125 cycles. Test targets are uncapped.

Training uses 15,338 clean windows. Augmented candidates use clean, dropout and bias copies. Dropout removes approximately 20% of active channels; bias shifts approximately 20% of channels by plus or minus 1.5 training standard deviations. Validation and test each use one endpoint per engine. Validation endpoints are truncated using a fixed seed. Select the winner by mean validation RMSE across clean, dropout and bias scenarios. Report MAE, RMSE and asymmetric NASA score on all official test endpoints.

The paired bootstrap uses the same 100 test engines and fixed fitted models; it does not capture training-seed variability. SHAP explains the clean XGBoost model's raw validation predictions, not causal effects or the selected LSTM.

## Reproduce the recorded benchmark

Obtain [CMAPSSData.zip from the official archive](https://zenodo.org/records/15346912). Publisher MD5: 79a22f36e80606c69d0e9e4da5bb2b7a. No raw data is bundled. The loader verifies the archive checksum and dataset structure.

The recorded CPU run used Python 3.13 and the direct versions in [requirements-recorded.txt](requirements-recorded.txt). These are observed versions, not a tested cross-platform lockfile; CPU PyTorch may require the official PyTorch package index.

```bash
python data.py --out data --archive CMAPSSData.zip
python train.py --data data --out runs/reproduction --epochs 10 --keras-backend torch --skip-tracking
python verify_run.py runs/reproduction
```

Use an empty output directory. No paid API or GPU required. For a native TensorFlow/MLflow run (not yet verified), use Python 3.12 and the Windows runner:

```powershell
powershell -ExecutionPolicy Bypass -File .\RUN_BENCHMARK.ps1
```

Or create a virtual environment, install `requirements.txt`, obtain the data and run `python train.py --data data --out runs/native --epochs 10`. Run tests with `python -m pytest -q`; for the recorded Keras backend set KERAS_BACKEND=torch before invoking pytest.

## Serve a trained model

After training, point MODEL_PATH to the generated model.joblib. Keep its associated .keras or .pt file in the same directory. Load only trusted model artifacts.

```powershell
$env:MODEL_PATH='runs/reproduction/model.joblib'
python -m uvicorn api:app --port 8000
```

Open http://localhost:8000/docs. POST /predict with exactly 20 chronological rows under the readings key. Each row must specify s1 through s21, using null for missing data. The API returns an estimate or a heuristic REVIEW status; /health indicates artifact presence only. This is a local demo, not an authenticated service.

MLflow UI (for a tracking-enabled run): `mlflow ui --backend-store-uri sqlite:///mlflow.db`. Docker build and deployment are not verified.

## Verification and limitations

- All nine models trained and reloaded in the recorded FD001 run; all 2,700 predictions and their metrics were verified.
- Eight tests passed; clean, missing-data and invalid-request API checks passed.
- SHAP additivity and plotting were checked in the original run.
- Single split/seed, FD001 only. No FD002–004, multi-seed or matched-compute ablations.
- Augmented neural networks see more optimizer steps at equal epochs. The observed improvement cannot be attributed exclusively to augmentation.
- Native TensorFlow, MLflow, Docker build and cloud deployment are not verified. No claim of state-of-the-art or operational safety.

## References

- [NASA C-MAPSS dataset archive](https://zenodo.org/records/15346912)
- [Sensor Time Series Deep Learning Benchmark](https://github.com/itamarFellus/Sensor-Time-Series-Deep-Learning-Benchmark-for-Predictive-Maintenance)
- [Predictive maintenance C-MAPSS project](https://github.com/aun151214/predictive-maintenance-cmapss)
- [Keras serialization](https://www.tensorflow.org/guide/keras/serialization_and_saving)
- [MLflow tracking](https://mlflow.org/docs/latest/tracking/)
- [SHAP TreeExplainer](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html)

The focus is a small explicit sensor-corruption comparison, rather than inventing a new algorithm or rebuilding an industrial platform. No source code was copied from the reference repositories; no commit-level lineage audit was performed.
