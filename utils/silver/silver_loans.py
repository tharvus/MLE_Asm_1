import os
import pyspark
import pyspark.sql.functions as F

from pyspark.sql.functions import col
from pyspark.sql.types import StringType, IntegerType, FloatType, DateType, DecimalType, TimestampType
import datetime
from datetime import datetime

def process_loans_silver(snapshot_date_str, bronze_directory, silver_daily_directory, spark):
    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d")
    partition_name = f"bronze-loan-daily{snapshot_date_str.replace('-', '_')}.csv"
    filepath = bronze_directory + "/" + partition_name

    df = spark.read.csv(filepath, header=True, inferSchema=True).withColumn("ingestion_timestamp", F.current_timestamp())
    print(f"loaded from: {filepath}, row count: {df.count()}")
    
    column_type_map = {
            "loan_id": StringType(),
            "Customer_ID": StringType(),
            "loan_start_date": DateType(),
            "tenure": IntegerType(),
            "installment_num": IntegerType(),
            "loan_amt": DecimalType(18, 2),
            "due_amt": DecimalType(18, 2),
            "paid_amt": DecimalType(18, 2),
            "overdue_amt": DecimalType(18, 2),
            "balance": DecimalType(18, 2),
            "snapshot_date": DateType(),
        }
    
    for column, new_type in column_type_map.items():
        df = df.withColumn(column, col(column).cast(new_type))

    # augment data: add month on book
    df = df.withColumn("mob", col("installment_num").cast(IntegerType()))

    # augment data: add days past due
    df = df.withColumn("installments_missed", F.ceil(col("overdue_amt") / col("due_amt")).cast(IntegerType())).fillna(0)
    df = df.withColumn("first_missed_date", F.when(col("installments_missed") > 0, F.add_months(col("snapshot_date"), -1 * col("installments_missed"))).cast(DateType()))
    df = df.withColumn("dpd", F.when(col("overdue_amt") > 0.0, F.datediff(col("snapshot_date"), col("first_missed_date"))).otherwise(0).cast(IntegerType()))

    df = df.withColumn("ingestion_timestamp", F.col("ingestion_timestamp").cast(TimestampType()))
    df = df.withColumn("snapshot_date", F.col("snapshot_date").cast(DateType()))

    # save to silver
    os.makedirs(silver_daily_directory, exist_ok=True)
    partition_name = f"silver-loan-daily{snapshot_date_str.replace('-', '_')}.parquet"
    filepath = silver_daily_directory + "/" + partition_name
    df.write.mode("overwrite").parquet(filepath)

    print("Saved to: ", filepath)

    return df



