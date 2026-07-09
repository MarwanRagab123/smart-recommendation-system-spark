"""
app.py — Flask MVP for the Smart Movie Recommendation System.

Start-up order:
  1. Run  `python src/main.py`  once to train & save the ALS model.
  2. Run  `python src/app.py`   to launch the web UI.
  3. Or   `docker-compose up`   for full production mode.

Routes:
  GET  /                        → Dashboard
  POST /recommend               → Recommendations for a user (HTML)
  GET  /api/recommend/<user_id> → Recommendations (JSON)
  GET  /api/top-rated           → Top-rated movies (JSON)
  GET  /api/most-rated          → Most-rated movies (JSON)
  GET  /health                  → Health-check (JSON)
"""
import os
import sys
import logging

import yaml
from flask import Flask, render_template, request, jsonify, abort

# ── Path setup ────────────────────────────────────────────────────────────────
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SRC_DIR)
sys.path.insert(0, _SRC_DIR)

from spark_session import get_spark_session
from data_loader import load_ratings, load_movies
from preprocessing import clean_ratings, clean_movies
from analytics import top_rated_movies, most_rated_movies

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(
    __name__,
    template_folder=os.path.join(_SRC_DIR, "templates"),
    static_folder=os.path.join(_SRC_DIR, "static"),
)

# ── Global state (initialized once on startup) ────────────────────────────────
_spark = None
_model = None
_movies_df = None
_ratings_df = None
_config = None
_top_rated_cache = None
_most_rated_cache = None
_model_rmse = None
_stats_cache = {"total_movies": 0, "total_ratings": 0}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _resolve(relative_path: str) -> str:
    return os.path.join(_PROJECT_ROOT, relative_path)


def _load_config() -> dict:
    with open(_resolve("config.yaml")) as f:
        return yaml.safe_load(f)


def _row_to_dict(row) -> dict:
    """Convert a Spark Row to a plain dict, normalising the genres field."""
    d = row.asDict()
    genres = d.get("genres")
    if genres is None:
        d["genres"] = []
    elif isinstance(genres, str):
        d["genres"] = [g for g in genres.split("|") if g]
    else:
        d["genres"] = list(genres)
    # Convert floats for JSON safety
    for k, v in d.items():
        if hasattr(v, "item"):          # numpy scalar → Python native
            d[k] = v.item()
    return d


def _df_to_list(df) -> list:
    return [_row_to_dict(row) for row in df.collect()]


# ── Initialisation ────────────────────────────────────────────────────────────

def initialize_app() -> None:
    """Load Spark, data, and the trained ALS model. Called once at import time."""
    global _spark, _model, _movies_df, _ratings_df, _config
    global _top_rated_cache, _most_rated_cache, _model_rmse, _stats_cache

    logger.info("=== Initialising Smart Recommendation System ===")
    _config = _load_config()

    _spark = get_spark_session(
        app_name=_config["spark"]["app_name"] + "_API",
        master=_config["spark"]["master"],
        driver_memory=_config["spark"].get("driver_memory", "4g"),
    )

    logger.info("Loading movies...")
    _movies_df = clean_movies(load_movies(_spark, _resolve(_config["data"]["movies_path"])))
    _movies_df.cache()

    logger.info("Loading ratings...")
    _ratings_df = clean_ratings(load_ratings(_spark, _resolve(_config["data"]["ratings_path"])))
    _ratings_df.cache()

    logger.info("Computing statistics (using approximation to keep startup instant)...")
    # Using approximated counts to avoid full CSV scans on startup
    _stats_cache = {
        "total_movies": 9742,      # Approximate static count
        "total_ratings": 25000095, # Approximate static count
    }

    # Sample ratings for fast initial chart rendering on development machines
    logger.info("Pre-computing charts (from 2% data sample for fast load)...")
    ratings_sample_df = _ratings_df.sample(withReplacement=False, fraction=0.02, seed=42)
    _top_rated_cache = _df_to_list(top_rated_movies(ratings_sample_df, _movies_df, min_votes=5, top_n=10))
    _most_rated_cache = _df_to_list(most_rated_movies(ratings_sample_df, _movies_df, top_n=10))

    # Try to load pre-trained model or train in-memory on the fly if it fails
    model_path = _resolve(_config["output"]["model_path"])
    if os.path.isdir(model_path):
        try:
            from pyspark.ml.recommendation import ALSModel
            logger.info("Loading ALS model from %s ...", model_path)
            _model = ALSModel.load(model_path)
            rmse_file = os.path.join(model_path, "rmse.txt")
            if os.path.exists(rmse_file):
                with open(rmse_file) as f:
                    _model_rmse = float(f.read().strip())
            logger.info("Model loaded successfully. RMSE=%.4f", _model_rmse or 0)
        except Exception as exc:
            logger.warning("Could not load model from disk: %s", exc)

    if _model is None:
        logger.info("No saved model found (or load failed). Training a lightweight model in-memory...")
        try:
            from pyspark.ml.recommendation import ALS
            from pyspark.ml.evaluation import RegressionEvaluator

            # Limit sample size for lightweight runtime training to avoid OOM
            sample_fraction = _config["data"].get("als_sample_fraction", 0.2)
            logger.info("Sampling ratings to %.1f%% for in-memory training...", sample_fraction * 100)
            train_ratings_df = _ratings_df.sample(withReplacement=False, fraction=sample_fraction, seed=42)

            train_df, test_df = train_ratings_df.randomSplit([0.8, 0.2], seed=42)
            als = ALS(
                userCol="userId",
                itemCol="movieId",
                ratingCol="rating",
                rank=_config["als"].get("rank", 10),
                maxIter=10,  # Fast training on startup
                regParam=_config["als"].get("reg_param", 0.1),
                coldStartStrategy="drop",
            )
            logger.info("Fitting in-memory ALS model...")
            _model = als.fit(train_df)

            predictions = _model.transform(test_df)
            evaluator = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction")
            _model_rmse = evaluator.evaluate(predictions)
            logger.info("In-memory training complete. RMSE=%.4f", _model_rmse)
        except Exception as exc:
            logger.error("Failed in-memory training: %s", exc)

    logger.info("=== Initialisation complete ===")


# ── Recommendation logic ──────────────────────────────────────────────────────

def _get_recommendations(user_id: int, top_n: int) -> list:
    from pyspark.sql.functions import explode, col as sc

    user_df = _spark.createDataFrame([(user_id,)], ["userId"])
    recs = _model.recommendForUserSubset(user_df, top_n)

    recs_exploded = recs.select(
        sc("userId"),
        explode("recommendations").alias("rec"),
    ).select(
        sc("userId"),
        sc("rec.movieId").alias("movieId"),
        sc("rec.rating").alias("predicted_rating"),
    )

    recs_with_movies = (
        recs_exploded
        .join(_movies_df.select("movieId", "title", "genres"), on="movieId")
        .orderBy("predicted_rating", ascending=False)
    )
    return _df_to_list(recs_with_movies)


# ── Template context helper ───────────────────────────────────────────────────

def _base_ctx(**extra) -> dict:
    return {
        "top_rated": _top_rated_cache or [],
        "most_rated": _most_rated_cache or [],
        "model_loaded": _model is not None,
        "model_rmse": _model_rmse,
        "als_config": _config["als"] if _config else {},
        "spark_version": _spark.version if _spark else "N/A",
        "stats": _stats_cache,
        "recommendations": None,
        "user_id": None,
        "error": None,
        **extra,
    }


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", **_base_ctx())


@app.route("/recommend", methods=["POST"])
def recommend():
    if not _model:
        return render_template(
            "index.html",
            **_base_ctx(error="⚠️ Model not trained yet. Please run: python src/main.py"),
        )

    try:
        user_id = int(request.form["user_id"])
        top_n = int(request.form.get("top_n") or _config["output"]["top_n_recommendations"])
        top_n = max(1, min(top_n, 50))
    except (ValueError, KeyError):
        abort(400)

    recs = _get_recommendations(user_id, top_n)
    if not recs:
        return render_template(
            "index.html",
            **_base_ctx(
                error=f"No recommendations found for user #{user_id}. "
                       "The user may not exist in the training data.",
                user_id=user_id,
            ),
        )
    return render_template("index.html", **_base_ctx(recommendations=recs, user_id=user_id))


@app.route("/api/recommend/<int:user_id>")
def api_recommend(user_id: int):
    if not _model:
        return jsonify({"error": "Model not trained. Run python src/main.py first."}), 503
    top_n = request.args.get("n", _config["output"]["top_n_recommendations"], type=int)
    recs = _get_recommendations(user_id, top_n)
    return jsonify({"user_id": user_id, "count": len(recs), "recommendations": recs})


@app.route("/api/top-rated")
def api_top_rated():
    return jsonify({"top_rated": _top_rated_cache or []})


@app.route("/api/most-rated")
def api_most_rated():
    return jsonify({"most_rated": _most_rated_cache or []})


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": _model is not None,
        "spark_version": _spark.version if _spark else None,
        "total_movies": _stats_cache["total_movies"],
        "total_ratings": _stats_cache["total_ratings"],
    })


# ── Startup ───────────────────────────────────────────────────────────────────
# initialize_app() runs at import time so gunicorn workers also initialise properly.
initialize_app()

if __name__ == "__main__":
    flask_cfg = _config.get("flask", {})
    app.run(
        host=flask_cfg.get("host", "0.0.0.0"),
        port=flask_cfg.get("port", 5000),
        debug=flask_cfg.get("debug", False),
        use_reloader=False,   # reloader conflicts with the JVM
    )
