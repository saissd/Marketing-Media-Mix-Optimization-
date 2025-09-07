from pyspark.sql import SparkSession, functions as F, Window
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = str(ROOT / "data" / "raw.csv")
OUT = str(ROOT / "data" / "spark_processed.parquet")

def main():
    spark = SparkSession.builder.appName("mmm-preprocess").getOrCreate()
    df = spark.read.csv(RAW, header=True, inferSchema=True)
    df = df.orderBy(F.col("week"))

    spend_cols = [c for c in df.columns if c.startswith("spend_")]
    w = Window.orderBy(F.col("week"))

    for c in spend_cols:
        df = df.withColumn(f"{c}_lag1", F.lag(F.col(c), 1).over(w))
        # Simple adstock approximation via running sum with decay isn't trivial in Spark SQL;
        # here we standardize to keep example light.
        df = df.fillna({f"{c}_lag1": 0.0})

    df.write.mode("overwrite").parquet(OUT)
    print(f"Wrote {OUT}")

if __name__ == "__main__":
    main()
