"""Kafka-to-Parquet Spark pipeline for durable offline training data."""
import os

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json, hour, when, dayofweek
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType, TimestampType

SCHEMA = StructType([
    StructField("transaction_id", StringType()),
    StructField("user_id", IntegerType()),
    StructField("amount", DoubleType()),
    StructField("currency", StringType()),
    StructField("merchant", StringType()),
    StructField("timestamp", TimestampType()),
    StructField("location", StringType()),
    StructField("is_fraud", IntegerType()),
])


def main() -> None:
    spark = (
        SparkSession.builder.appName("RealTimeFraudFeatures")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    raw = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"))
        .option("subscribe", os.getenv("KAFKA_TOPIC", "transactions.raw"))
        .option("startingOffsets", "latest").load()
    )
    transactions = raw.select(from_json(col("value").cast("string"), SCHEMA).alias("t")).select("t.*")
    featured = (
        transactions.withColumn("transaction_hour", hour("timestamp"))
        .withColumn("is_night", when((hour("timestamp") >= 22) | (hour("timestamp") < 5), 1).otherwise(0))
        .withColumn("is_weekend", when(dayofweek("timestamp").isin(1, 7), 1).otherwise(0))
        .withColumn("merchant_risk", when(col("merchant").isin("QuickCash", "GlobalDigital", "FastMoneyX"), 1).otherwise(0))
    )
    query = (
        featured.writeStream.format("parquet").outputMode("append")
        .option("path", os.getenv("FEATURE_OUTPUT_PATH", "data/stream_features"))
        .option("checkpointLocation", os.getenv("CHECKPOINT_PATH", "data/checkpoints/features"))
        .start()
    )
    query.awaitTermination()


if __name__ == "__main__":
    main()

