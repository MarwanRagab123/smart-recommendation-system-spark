from pyspark.sql import DataFrame
from pyspark.sql.functions import col, lower, regexp_replace, split


def clean_ratings(df: DataFrame) -> DataFrame:
    """Drop nulls and cast columns to correct types."""
    df = df.dropna(subset=["userId", "movieId", "rating"])
    df = df.withColumn("userId", col("userId").cast("integer"))
    df = df.withColumn("movieId", col("movieId").cast("integer"))
    df = df.withColumn("rating", col("rating").cast("float"))
    return df


def clean_movies(df: DataFrame) -> DataFrame:
    """Split genres into an array and create a searchable normalized title column.

    Bug fix: original regex `\\s+` removed ALL whitespace from titles.
    Now only strips non-alphanumeric characters (keeps spaces) for proper normalization.
    """
    df = df.withColumn("genres", split(col("genres"), r"\|"))
    df = df.withColumn(
        "title_normalized",
        lower(regexp_replace(col("title"), r"[^a-zA-Z0-9\s]", ""))
    )
    return df
