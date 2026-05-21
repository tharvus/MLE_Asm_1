import pyspark
import pyspark.sql.functions as F

from pyspark.sql.functions import col
from pyspark.sql.types import StringType, IntegerType, FloatType, DateType, DecimalType, TimestampType
import datetime
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
from utils.silver.silver_utils import remove_trailing_pattern, remove_disallowed_characters, replace_placeholder_with_null, apply_column_bounds

def process_clickstream_silver(snapshot_date_str, bronze_directory, silver_daily_directory, spark):
    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d")
    partition_name = f"feature-clickstream-daily{snapshot_date_str.replace('-', '_')}.csv"
    filepath = bronze_directory + "/" + partition_name

    df = spark.read.csv(filepath, header=True, inferSchema=True).withColumn("ingestion_timestamp", F.current_timestamp())
    print(f"loaded from: {filepath}, row count: {df.count()}")

    fe_cols = ["fe_1", "fe_2", "fe_3", "fe_4", "fe_5", "fe_6", "fe_7", "fe_8", "fe_9", "fe_10", "fe_11", "fe_12", "fe_13", "fe_14", "fe_15", "fe_16", "fe_17", "fe_18", "fe_19", "fe_20"]

    df = clean_clickstream_df(df, fe_cols)

    # save to silver
    partition_name = f"silver-feature-clickstream-daily{snapshot_date_str.replace('-', '_')}.parquet"
    filepath = silver_daily_directory + "/" + partition_name
    df.write.mode("overwrite").parquet(filepath)

    print("Saved to: ", filepath)

    return df

def clean_clickstream_df(df, col_names):
    # for all the fe columns, just cast to an integer
    for col_name in col_names:
        df = df.withColumn(col_name, F.col(col_name).cast(IntegerType()))

    df = df.withColumn("ingestion_timestamp", F.col("ingestion_timestamp").cast(TimestampType()))
    df = df.withColumn("snapshot_date", F.col("snapshot_date").cast(DateType()))
    return df