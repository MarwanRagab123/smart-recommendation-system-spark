"""
test/test_basic.py — Pytest unit tests for the Smart Recommendation System.

Run with:
    pytest test/ -v
"""
import os
import sys
import pytest

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


# ── Spark fixture (session-scoped → created once for all tests) ─
@pytest.fixture(scope="session")
def spark():
    from spark_session import get_spark_session
    session = get_spark_session(
        app_name="TestSession",
        master="local[2]",
        driver_memory="1g",
    )
    yield session
    session.stop()


# ── SparkSession ─────────────────────────────────────────────────
class TestSparkSession:
    def test_session_created(self, spark):
        assert spark is not None

    def test_version_is_string(self, spark):
        assert isinstance(spark.version, str)
        assert len(spark.version) > 0


# ── Preprocessing ────────────────────────────────────────────────
class TestPreprocessing:
    def test_clean_ratings_drops_nulls(self, spark):
        from pyspark.sql.types import StructType, StructField, IntegerType, FloatType, LongType
        from preprocessing import clean_ratings

        schema = StructType([
            StructField("userId",    IntegerType()),
            StructField("movieId",   IntegerType()),
            StructField("rating",    FloatType()),
            StructField("timestamp", LongType()),
        ])
        data = [
            (1, 1, 4.0, 964982703),
            (None, 2, 3.0, 964982703),   # should be dropped
            (3, None, 5.0, 964982703),   # should be dropped
        ]
        df = spark.createDataFrame(data, schema=schema)
        cleaned = clean_ratings(df)
        assert cleaned.count() == 1

    def test_clean_ratings_casts_types(self, spark):
        from preprocessing import clean_ratings

        raw = spark.createDataFrame(
            [("1", "10", "4.5", "123456")],
            ["userId", "movieId", "rating", "timestamp"],
        )
        cleaned = clean_ratings(raw)
        fields = {f.name: f.dataType.simpleString() for f in cleaned.schema.fields}
        assert fields["userId"]  == "int"
        assert fields["movieId"] == "int"
        assert fields["rating"]  == "float"

    def test_clean_movies_splits_genres(self, spark):
        from preprocessing import clean_movies
        from pyspark.sql.types import StructType, StructField, IntegerType, StringType

        schema = StructType([
            StructField("movieId", IntegerType()),
            StructField("title",   StringType()),
            StructField("genres",  StringType()),
        ])
        df = spark.createDataFrame([(1, "Toy Story (1995)", "Animation|Children|Comedy")], schema)
        cleaned = clean_movies(df)
        row = cleaned.collect()[0]
        assert isinstance(row["genres"], list)
        assert "Animation" in row["genres"]
        assert len(row["genres"]) == 3

    def test_title_normalized_keeps_spaces(self, spark):
        """Regression: original code stripped ALL whitespace from title."""
        from preprocessing import clean_movies
        from pyspark.sql.types import StructType, StructField, IntegerType, StringType

        schema = StructType([
            StructField("movieId", IntegerType()),
            StructField("title",   StringType()),
            StructField("genres",  StringType()),
        ])
        df = spark.createDataFrame([(1, "Toy Story (1995)", "Comedy")], schema)
        cleaned = clean_movies(df)
        norm = cleaned.collect()[0]["title_normalized"]
        # Should contain spaces — "toy story 1995" not "toystory1995"
        assert " " in norm


# ── Analytics ────────────────────────────────────────────────────
class TestAnalytics:
    def _make_data(self, spark):
        from preprocessing import clean_ratings, clean_movies
        from pyspark.sql.types import (
            StructType, StructField, IntegerType, FloatType, LongType, StringType
        )
        r_schema = StructType([
            StructField("userId",    IntegerType()),
            StructField("movieId",   IntegerType()),
            StructField("rating",    FloatType()),
            StructField("timestamp", LongType()),
        ])
        m_schema = StructType([
            StructField("movieId", IntegerType()),
            StructField("title",   StringType()),
            StructField("genres",  StringType()),
        ])
        # 100 ratings for movie 1, 5 for movie 2
        ratings = [(i, 1, 4.0, 0) for i in range(100)] + [(i, 2, 5.0, 0) for i in range(5)]
        movies  = [(1, "Popular Movie", "Action"), (2, "Rare Movie", "Drama")]
        rdf = clean_ratings(spark.createDataFrame(ratings, r_schema))
        mdf = clean_movies(spark.createDataFrame(movies,  m_schema))
        return rdf, mdf

    def test_top_rated_returns_dataframe(self, spark):
        from analytics import top_rated_movies
        rdf, mdf = self._make_data(spark)
        result = top_rated_movies(rdf, mdf, min_votes=5, top_n=5)
        assert result.count() >= 1

    def test_top_rated_has_expected_columns(self, spark):
        from analytics import top_rated_movies
        rdf, mdf = self._make_data(spark)
        result = top_rated_movies(rdf, mdf, min_votes=5, top_n=5)
        assert set(result.columns) == {"movieId", "title", "genres", "avg_rating", "num_ratings"}

    def test_most_rated_orders_correctly(self, spark):
        from analytics import most_rated_movies
        rdf, mdf = self._make_data(spark)
        result = most_rated_movies(rdf, mdf, top_n=2)
        rows = result.collect()
        # Movie 1 has 100 ratings, should be first
        assert rows[0]["movieId"] == 1
