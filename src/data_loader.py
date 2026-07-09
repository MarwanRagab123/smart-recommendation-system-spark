from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.types import (
    StructType, StructField,
    IntegerType, FloatType, LongType, StringType,
)

# Explicit schemas avoid the costly inferSchema full-scan pass on large CSVs
RATINGS_SCHEMA = StructType([
    StructField("userId",    IntegerType(), nullable=True),
    StructField("movieId",   IntegerType(), nullable=True),
    StructField("rating",    FloatType(),   nullable=True),
    StructField("timestamp", LongType(),    nullable=True),
])

MOVIES_SCHEMA = StructType([
    StructField("movieId", IntegerType(), nullable=True),
    StructField("title",   StringType(),  nullable=True),
    StructField("genres",  StringType(),  nullable=True),
])


def load_ratings(spark: SparkSession, file_path: str) -> DataFrame:
    """Load ratings CSV into a Spark DataFrame with an explicit schema.

    Args:
        spark: Active SparkSession.
        file_path: Path to the ratings CSV file.

    Returns:
        Spark DataFrame with columns: userId, movieId, rating, timestamp.
    """
    return spark.read.csv(file_path, header=True, schema=RATINGS_SCHEMA)


def load_movies(spark: SparkSession, file_path: str) -> DataFrame:
    """Load movies CSV into a Spark DataFrame with an explicit schema.

    Args:
        spark: Active SparkSession.
        file_path: Path to the movies CSV file.

    Returns:
        Spark DataFrame with columns: movieId, title, genres.
    """
    return spark.read.csv(file_path, header=True, schema=MOVIES_SCHEMA)