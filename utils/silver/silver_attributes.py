import os
import pyspark
import pyspark.sql.functions as F

from pyspark.sql.functions import col
from pyspark.sql.types import StringType, IntegerType, FloatType, DateType, DecimalType, TimestampType
import datetime
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
from utils.silver.silver_utils import remove_disallowed_characters, apply_column_bounds

def clean_attributes_df(df):
    # Name: remove special characters
    df = remove_disallowed_characters(df, "Name", pattern=r"[^A-Za-z0-9 ]")
    
    # SSN: keep only digits and hyphens
    df = remove_disallowed_characters(df, "SSN", pattern=r"[^0-9-]")
    
    # Occupation: remove underscores
    df = remove_disallowed_characters(df, "Occupation", pattern=r"_")
    
    # Age: values below 0 or above 100 become NULL
    df = df.withColumn("Age", F.col("Age").cast(IntegerType()))
    
    column_bounds_map = {"Age": {"min": 0, "max": 100}}
    df = apply_column_bounds(df, column_bounds_map)

    df = df.withColumn("ingestion_timestamp", F.col("ingestion_timestamp").cast(TimestampType()))
    df = df.withColumn("snapshot_date", F.col("snapshot_date").cast(DateType()))

    return df

def process_attributes_silver(snapshot_date_str, bronze_directory, silver_daily_directory, spark):
    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d")
    partition_name = f"feature-attributes-daily{snapshot_date_str.replace('-', '_')}.csv"
    filepath = bronze_directory + "/" + partition_name

    df = spark.read.csv(filepath, header=True, inferSchema=True).withColumn("ingestion_timestamp", F.current_timestamp())
    print(f"loaded from: {filepath}, row count: {df.count()}")

    df = clean_attributes_df(df)

    # save to silver
    os.makedirs(silver_daily_directory, exist_ok=True)
    partition_name = f"silver-feature-attributes-daily{snapshot_date_str.replace('-', '_')}.parquet"
    filepath = silver_daily_directory + "/" + partition_name
    df.write.mode("overwrite").parquet(filepath)

    print("Saved to: ", filepath)

    return df

