import logging
import os

from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql import DataFrame

logger = logging.getLogger(__name__)


def train_als_model(
    ratings_df: DataFrame,
    als_config: dict,
    model_path: str = None,
):
    """Split data, train ALS model, evaluate with RMSE, and save to disk.

    Args:
        ratings_df: Cleaned ratings DataFrame (userId, movieId, rating).
        als_config: Dict with ALS hyperparameters from config.yaml.
        model_path: If provided, the trained model is saved here.

    Returns:
        Tuple of (ALSModel, rmse_float).
    """
    train_ratio = als_config.get("train_ratio", 0.8)
    test_ratio = round(1 - train_ratio, 2)
    seed = als_config.get("seed", 42)

    logger.info("Splitting data: %.0f%% train / %.0f%% test", train_ratio * 100, test_ratio * 100)
    train_df, test_df = ratings_df.randomSplit([train_ratio, test_ratio], seed=seed)

    als = ALS(
        userCol="userId",
        itemCol="movieId",
        ratingCol="rating",
        rank=als_config.get("rank", 10),
        maxIter=als_config.get("max_iter", 15),
        regParam=als_config.get("reg_param", 0.1),
        coldStartStrategy=als_config.get("cold_start_strategy", "drop"),
    )

    logger.info("Fitting ALS model (rank=%d, maxIter=%d, regParam=%.3f)...",
                als.getRank(), als.getMaxIter(), als.getRegParam())
    model = als.fit(train_df)

    predictions = model.transform(test_df)
    evaluator = RegressionEvaluator(
        metricName="rmse", labelCol="rating", predictionCol="prediction"
    )
    rmse = evaluator.evaluate(predictions)
    logger.info("RMSE on test set: %.4f", rmse)

    if model_path:
        logger.info("Saving model to %s ...", model_path)
        model.write().overwrite().save(model_path)

        # Save RMSE alongside model for the Flask app to display
        rmse_file = os.path.join(model_path, "rmse.txt")
        with open(rmse_file, "w") as f:
            f.write(str(rmse))
        logger.info("Model and RMSE saved successfully.")

    return model, rmse
