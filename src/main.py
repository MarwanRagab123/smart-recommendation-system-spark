"""
main.py — Entry point for training the Smart Recommendation System.

Run from the project root:
    python src/main.py

This script will:
1. Load config.yaml
2. Start a Spark session
3. Load & clean ratings + movies data
4. Compute top-rated and most-rated charts
5. Sample ratings data if configured (to prevent memory OOM on machines with small pagefile/RAM)
6. Train the ALS model
7. Save the model to disk (models/als_model)
8. Generate sample recommendations for all users
"""
import os
import sys
import logging
import yaml

# ── Path setup: makes imports work regardless of CWD ──────────────────────────
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SRC_DIR)
sys.path.insert(0, _SRC_DIR)

from spark_session import get_spark_session
from data_loader import load_ratings, load_movies
from preprocessing import clean_ratings, clean_movies
from analytics import top_rated_movies, most_rated_movies
from train import train_als_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config(filename: str = "config.yaml") -> dict:
    """Load YAML config relative to the project root."""
    config_path = os.path.join(_PROJECT_ROOT, filename)
    with open(config_path) as f:
        return yaml.safe_load(f)


def resolve(relative_path: str) -> str:
    """Resolve a relative path against the project root."""
    return os.path.join(_PROJECT_ROOT, relative_path)


def main() -> None:
    config = load_config()

    logger.info("Creating Spark session...")
    spark = get_spark_session(
        app_name=config["spark"]["app_name"],
        master=config["spark"]["master"],
        driver_memory=config["spark"].get("driver_memory", "2g"),
    )

    logger.info("Loading data...")
    ratings_df = load_ratings(spark, resolve(config["data"]["ratings_path"]))
    movies_df = load_movies(spark, resolve(config["data"]["movies_path"]))

    logger.info("Cleaning data...")
    ratings_df = clean_ratings(ratings_df)
    movies_df = clean_movies(movies_df)

    logger.info("Top rated movies:")
    top_rated_movies(ratings_df, movies_df).show(truncate=False)

    logger.info("Most rated movies:")
    most_rated_movies(ratings_df, movies_df).show(truncate=False)

    # Apply sampling if configured to prevent Java OOM (e.g. on 25M+ dataset)
    sample_fraction = config["data"].get("als_sample_fraction", 1.0)
    if sample_fraction < 1.0:
        seed = config["data"].get("als_sample_seed", 42)
        logger.info(f"Sampling ratings to {sample_fraction*100}% to avoid OOM memory pressure (seed={seed})...")
        train_ratings_df = ratings_df.sample(withReplacement=False, fraction=sample_fraction, seed=seed)
    else:
        train_ratings_df = ratings_df

    logger.info("Training ALS model...")
    model_path = resolve(config["output"]["model_path"])
    model, rmse = train_als_model(train_ratings_df, config["als"], model_path)
    logger.info("Training complete. RMSE=%.4f | Model saved to: %s", rmse, model_path)

    logger.info("Generating recommendations for all users (top %d)...",
                config["output"]["top_n_recommendations"])
    recommendations = model.recommendForAllUsers(config["output"]["top_n_recommendations"])
    recommendations.show(5, truncate=False)

    spark.stop()
    logger.info("Done! You can now run the Flask UI: python src/app.py")


if __name__ == "__main__":
    main()
