from pyspark.sql import DataFrame
from pyspark.sql.functions import avg, count, round as spark_round


def top_rated_movies(
    ratings_df: DataFrame,
    movies_df: DataFrame,
    min_votes: int = 50,
    top_n: int = 10,
) -> DataFrame:
    """Return top N movies by average rating (with a minimum vote threshold).

    Args:
        ratings_df: Cleaned ratings DataFrame.
        movies_df: Cleaned movies DataFrame.
        min_votes: Minimum number of ratings required to qualify.
        top_n: Number of results to return.

    Returns:
        DataFrame with columns: movieId, title, genres, avg_rating, num_ratings.
    """
    stats = (
        ratings_df.groupBy("movieId")
        .agg(
            spark_round(avg("rating"), 2).alias("avg_rating"),
            count("rating").alias("num_ratings"),
        )
        .filter(f"num_ratings >= {min_votes}")
    )
    return (
        stats.join(movies_df, on="movieId")
        .orderBy("avg_rating", ascending=False)
        .limit(top_n)
        .select("movieId", "title", "genres", "avg_rating", "num_ratings")
    )


def most_rated_movies(
    ratings_df: DataFrame,
    movies_df: DataFrame,
    top_n: int = 10,
) -> DataFrame:
    """Return top N movies by number of ratings.

    Args:
        ratings_df: Cleaned ratings DataFrame.
        movies_df: Cleaned movies DataFrame.
        top_n: Number of results to return.

    Returns:
        DataFrame with columns: movieId, title, genres, num_ratings.
    """
    stats = ratings_df.groupBy("movieId").agg(count("rating").alias("num_ratings"))
    return (
        stats.join(movies_df, on="movieId")
        .orderBy("num_ratings", ascending=False)
        .limit(top_n)
        .select("movieId", "title", "genres", "num_ratings")
    )
