# CineAI — Smart Movie Recommendation System

A production-ready movie recommendation system built with **Apache Spark MLlib (ALS)** and a **Flask web UI**, using the [MovieLens](https://grouplens.org/datasets/movielens/) dataset.

---

## 🏗️ Architecture

```
smart-recommendation-system/
├── src/
│   ├── main.py           # Training pipeline entry point
│   ├── app.py            # Flask web application
│   ├── spark_session.py  # Spark session factory
│   ├── data_loader.py    # CSV loaders with explicit schemas
│   ├── preprocessing.py  # Data cleaning & feature engineering
│   ├── analytics.py      # Top-rated & most-rated charts
│   ├── train.py          # ALS model training + evaluation
│   ├── templates/
│   │   └── index.html    # Jinja2 UI template
│   └── static/
│       ├── css/style.css
│       └── js/app.js
├── data/
│   ├── rating.csv        # MovieLens ratings (~660 MB)
│   └── movie.csv         # MovieLens movies
├── models/               # Trained ALS model saved here
├── test/
│   └── test_basic.py     # Pytest test suite
├── config.yaml           # All configuration
├── Dockerfile            # Production Docker image
├── docker-compose.yml    # Easy single-command startup
└── pyproject.toml
```

---

## ⚙️ Configuration (`config.yaml`)

| Key | Default | Description |
|-----|---------|-------------|
| `spark.driver_memory` | `4g` | Spark driver heap size |
| `als.rank` | `10` | Number of latent factors |
| `als.max_iter` | `15` | Training iterations |
| `als.reg_param` | `0.1` | Regularisation parameter |
| `output.model_path` | `models/als_model` | Where model is saved |
| `output.top_n_recommendations` | `10` | Default recommendations per user |

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -e ".[dev]"
```

### 2. Train the model

```bash
python src/main.py
```

> ⚠️ First run loads ~660 MB of ratings — expect ~5-10 min depending on your machine.
> The trained model is saved to `models/als_model`.

### 3. Launch the web UI

```bash
python src/app.py
```

Open [http://localhost:5000](http://localhost:5000) in your browser.

---

## 🐳 Docker (Production)

### Build & run with Docker Compose

```bash
# Build image
docker compose build

# Run (mounts data/ and models/ as volumes)
docker compose up
```

Open [http://localhost:5000](http://localhost:5000).

> **Note:** Train the model locally first (`python src/main.py`) — the `models/` directory is mounted into the container so the pre-trained model is available instantly without retraining inside Docker.

### Manual Docker run

```bash
docker build -t cineai .

docker run -p 5000:5000 \
  -v ./data:/app/data \
  -v ./models:/app/models \
  cineai
```

---

## 🌐 API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Web dashboard |
| `POST` | `/recommend` | Get recommendations (form: `user_id`, `top_n`) |
| `GET` | `/api/recommend/<user_id>?n=10` | Recommendations (JSON) |
| `GET` | `/api/top-rated` | Top-rated movies (JSON) |
| `GET` | `/api/most-rated` | Most-rated movies (JSON) |
| `GET` | `/health` | Health check (JSON) |

### Example API usage

```bash
# Get top 5 recommendations for user 42
curl http://localhost:5000/api/recommend/42?n=5

# Top-rated movies
curl http://localhost:5000/api/top-rated
```

---

## 🧪 Tests

```bash
pytest test/ -v
```

---

## 🤔 Design Decisions

- **Single Gunicorn worker**: PySpark embeds a JVM — multiple workers would cause JVM conflicts. One worker + `--preload` is the correct production pattern.
- **Explicit CSV schemas**: `inferSchema=True` on a 660 MB file triggers a full scan pass. Explicit schemas cut load time significantly.
- **Model persistence**: The ALS model is saved to disk after training so the Flask app only loads it — no retraining on startup.
- **Pre-computed charts**: Top-rated and most-rated charts are computed once at app startup and cached in memory for instant serving.
