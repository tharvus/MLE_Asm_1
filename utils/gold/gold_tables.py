import pyspark
import pyspark.sql.functions as F

from pyspark.sql.functions import col
from pyspark.sql.types import StringType, IntegerType, FloatType, DateType, DecimalType, TimestampType
import datetime
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta

from functools import reduce

def build_gold_tables(loans_dates, financials_dates, attributes_dates, clickstream_dates, list_of_directories, gold_features_directory, spark):
    loans_dir = list_of_directories[0]
    financials_dir = list_of_directories[1]
    attributes_dir = list_of_directories[2]
    clickstream_dir = list_of_directories[3]

    loans_dfs = []
    financials_dfs = []
    attributes_dfs = []
    clickstream_dfs = []

    for snapshot_date_str in loans_dates:
        loans_path = loans_dir + "/" + f"silver-loan-daily{snapshot_date_str.replace('-', '_')}.parquet"
        loans_dfs.append(spark.read.parquet(loans_path))

    for snapshot_date_str in financials_dates:
        financials_path = financials_dir + "/" + f"silver-financials-daily{snapshot_date_str.replace('-', '_')}.parquet"
        financials_dfs.append(spark.read.parquet(financials_path))

    for snapshot_date_str in attributes_dates:
        attributes_path = attributes_dir + "/" + f"silver-feature-attributes-daily{snapshot_date_str.replace('-', '_')}.parquet"
        attributes_dfs.append(spark.read.parquet(attributes_path))

    for snapshot_date_str in clickstream_dates:
        clickstream_path = clickstream_dir + "/" + f"silver-feature-clickstream-daily{snapshot_date_str.replace('-', '_')}.parquet"
        clickstream_dfs.append(spark.read.parquet(clickstream_path))
    
    df_loans = reduce(lambda df1, df2: df1.unionByName(df2), loans_dfs)
    df_financials = reduce(lambda df1, df2: df1.unionByName(df2), financials_dfs)
    df_attributes = reduce(lambda df1, df2: df1.unionByName(df2), attributes_dfs)
    df_clickstream = reduce(lambda df1, df2: df1.unionByName(df2), clickstream_dfs)

    print(df_loans.count())
    df_loans_application = df_loans.filter(F.col("installment_num") == 0)
    print(df_loans_application.count())

    df_financials = df_financials.drop("ingestion_timestamp", "source_folder")
    df_attributes = df_attributes.drop("ingestion_timestamp", "source_folder")
    df_clickstream = df_clickstream.drop("ingestion_timestamp", "source_folder")

    df_features = (
        df_loans_application.alias("loan")
        .join(df_financials.alias("finan"), on=["Customer_ID", "snapshot_date"], how="left")
        .join(df_attributes.alias("attr"), on=["Customer_ID", "snapshot_date"], how="left")
        .join(df_clickstream.alias("clicks"), on=["Customer_ID", "snapshot_date"], how="left")
    )
    
    df_features = df_features.drop("Name", "SSN")
    
    df_features.write.mode("overwrite").partitionBy("snapshot_date").parquet(gold_features_directory)

    return df_features