from pyspark.sql import SparkSession


def get_spark_session(
    app_name: str = "SmartRecommendationSystem",
    master: str = "local[2]",
    driver_memory: str = "2g",
) -> SparkSession:
    """Create and return a memory-optimised SparkSession."""
    return (
        SparkSession.builder
        .appName(app_name)
        .master(master)
        .config("spark.driver.memory", driver_memory)
        .config("spark.driver.maxResultSize", "1g")
        .config("spark.sql.shuffle.partitions", "20")
        .config("spark.default.parallelism", "4")
        .config("spark.memory.fraction", "0.6")
        .config("spark.memory.storageFraction", "0.3")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.rdd.compress", "true")
        .getOrCreate()
    )
