import os
from datetime import datetime
from pyspark.sql.functions import col


def process_clickstream_bronze(snapshot_date_str, bronze_dir, raw_file_path, spark):
    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d")

    df = spark.read.csv(raw_file_path, header=True, inferSchema=True).filter(col("snapshot_date") == snapshot_date)

    os.makedirs(bronze_dir, exist_ok=True)
    filepath = bronze_dir + "/" + f"feature-clickstream-daily{snapshot_date_str.replace('-', '_')}.csv"
    df.toPandas().to_csv(filepath, index=False)
    print(f"saved to: {filepath}")

    return df
