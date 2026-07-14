# model-deployment

Deploying the tuned Titanic survival prediction model as a containerized REST API, built as part of the CodeMore Data Science internship track (Week 4, Task 2).

## 🎯 Objective

Containerize a trained ML model with Docker, expose it via an API endpoint, and verify the endpoint actually works.

## 📁 Repository Structure

```
model-deployment/
├── README.md
├── requirements.txt
├── Dockerfile
├── test_api.py                       # Endpoint smoke tests
├── data/
│   └── featured_dataset.csv          # Training data (from Week 3 Task 1)
├── model/
│   ├── train_model.py                # Trains and serializes the final model
│   ├── model.pkl                     # Serialized RandomForestClassifier
│   └── model_metadata.json           # Hyperparameters, features, test metrics
├── app/
│   └── app.py                        # Flask API (/health, /info, /predict)
└── docs/
    ├── deployment_documentation.md   # Architecture, endpoints, deployment steps
    └── api_test_output.txt           # Real output from running the test suite
```

## 🧠 Model

Random Forest (tuned via RandomizedSearchCV in Week 3, Task 1) — **79.89% test accuracy, 0.7391 F1**.

## 🔌 API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Liveness check |
| `/info` | GET | Model metadata |
| `/predict` | POST | Survival prediction (single or batch) |

## 🚀 Run Locally

```bash
pip install -r requirements.txt
python model/train_model.py   # trains + saves model.pkl
python app/app.py             # starts API on :5000
python test_api.py            # runs the test suite
```

## 🐳 Run via Docker

```bash
docker build -t titanic-predictor .
docker run -p 5000:5000 titanic-predictor
python test_api.py --host http://127.0.0.1:5000
```

**Note:** No Docker daemon was available in the development sandbox, so the Docker build/run steps above were written and reviewed but not executed as part of this submission — only the underlying Flask app was actually run and tested (all 5 endpoint tests passed, see `docs/api_test_output.txt`). See `docs/deployment_documentation.md` §7 for full details and the recommended verification step before final submission.

## 🛠️ Tools Used

- Python (scikit-learn, joblib, Flask, pandas)
- Docker
- Git & GitHub

## 📝 Status

Task: **Deploying a Machine Learning Model** — Week 4, Task 2
