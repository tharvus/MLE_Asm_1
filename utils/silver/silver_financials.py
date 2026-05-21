import os
import pyspark
import pyspark.sql.functions as F

from pyspark.sql.functions import col
from pyspark.sql.types import StringType, IntegerType, FloatType, DateType, DecimalType, TimestampType
import datetime
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
from utils.silver.silver_utils import remove_trailing_pattern, remove_disallowed_characters, replace_placeholder_with_null, apply_column_bounds

def process_financials_silver(snapshot_date_str, bronze_directory, silver_daily_directory, spark):
    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d")
    partition_name = f"feature-financials-daily{snapshot_date_str.replace('-', '_')}.csv"
    filepath = bronze_directory + "/" + partition_name

    df = spark.read.csv(filepath, header=True, inferSchema=True).withColumn("ingestion_timestamp", F.current_timestamp())
    print(f"loaded from: {filepath}, row count: {df.count()}")

    df = clean_financials_df(df)

    non_negative_cols = ["Annual_Income", "Monthly_Inhand_Salary", "Num_Bank_Accounts", "Num_Credit_Card", "Interest_Rate", "Num_of_Loan", "Delay_from_due_date", "Num_of_Delayed_Payment", "Num_Credit_Inquiries", "Outstanding_Debt", "Credit_Utilization_Ratio", "Credit_History_Age", "Total_EMI_per_month", "Amount_invested_monthly"]

    df = handle_all_negative_numericals_financial(df, non_negative_cols)

    column_bounds_map = {
        "Annual_Income": {"min": 0, "max": None},
        "Monthly_Inhand_Salary": {"min": 0, "max": None},
        "Outstanding_Debt": {"min": 0, "max": None},
        "Total_EMI_per_month": {"min": 0, "max": None},
        "Changed_Credit_Limit": {"min": None, "max": None},
        "Num_Bank_Accounts": {"min": 0, "max": 11},
        "Num_Credit_Card": {"min": 0, "max": 25},
        "Interest_Rate": {"min": 0, "max": 100},
        "Num_of_Loan": {"min": 0, "max": 9},
        "Delay_from_due_date": {"min": 0, "max": 99},
        "Num_of_Delayed_Payment": {"min": 0, "max": 30},
        "Num_Credit_Inquiries": {"min": 0, "max": 20}
    }

    df = apply_column_bounds(df, column_bounds_map)

    # save to silver
    os.makedirs(silver_daily_directory, exist_ok=True)
    partition_name = f"silver-financials-daily{snapshot_date_str.replace('-', '_')}.parquet"
    filepath = silver_daily_directory + "/" + partition_name
    df.write.mode("overwrite").parquet(filepath)

    print("Saved to: ", filepath)

    return df
    
def clean_financials_df(df):
    # orchestration of everything
    df = cast_discrete_numeric_financials_df(df)
    df = cast_continuous_numeric_financials_df(df)
    df = cast_string_financial_df(df)
    df = cast_categorical_financial_df(df)

    df = df.withColumn("ingestion_timestamp", F.col("ingestion_timestamp").cast(TimestampType()))
    df = df.withColumn("snapshot_date", F.col("snapshot_date").cast(DateType()))
    return df


def cast_discrete_numeric_financials_df(df):
    # Num_Bank_Accounts
    df = df.withColumn("Num_Bank_Accounts", F.col("Num_Bank_Accounts").cast(IntegerType()))

    # Num_Credit_Card
    df = df.withColumn("Num_Credit_Card", F.col("Num_Credit_Card").cast(IntegerType()))

    # Interest_Rate
    df = df.withColumn("Interest_Rate", F.col("Interest_Rate").cast(IntegerType()))

    # Num_of_Loan
    df = remove_trailing_pattern(df, "Num_of_Loan", pattern=r"_")
    df = df.withColumn("Num_of_Loan", F.col("Num_of_Loan").cast(IntegerType()))

    # Delay_from_due_date
    df = df.withColumn("Delay_from_due_date", F.col("Delay_from_due_date").cast(IntegerType()))

    # Num_Credit_Inquiries
    df = remove_trailing_pattern(df, "Num_Credit_Inquiries", pattern=r"_")
    df = df.withColumn("Num_Credit_Inquiries", F.col("Num_Credit_Inquiries").cast(IntegerType()))

    # Num_of_Delayed_Payment
    df = remove_trailing_pattern(df, "Num_of_Delayed_Payment", pattern=r"_")
    df = df.withColumn("Num_of_Delayed_Payment", F.col("Num_of_Delayed_Payment").cast(IntegerType()))
    
    return df


def cast_continuous_numeric_financials_df(df):
    # Annual_Income
    df = remove_trailing_pattern(df, "Annual_Income", pattern=r"_")
    df = df.withColumn("Annual_Income", F.col("Annual_Income").cast(DecimalType(18, 2)))

    # Monthly_Inhand_Salary
    df = remove_trailing_pattern(df, "Monthly_Inhand_Salary", pattern=r"_")
    df = df.withColumn("Monthly_Inhand_Salary", F.col("Monthly_Inhand_Salary").cast(DecimalType(18, 2)))

    # Changed_Credit_Limit
    df = remove_disallowed_characters(df, "Changed_Credit_Limit", pattern=r"_")
    df = df.withColumn("Changed_Credit_Limit", F.col("Changed_Credit_Limit").cast(DecimalType(18, 2)))

    # Outstanding_Debt
    df = remove_trailing_pattern(df, "Outstanding_Debt", pattern=r"_")
    df = df.withColumn("Outstanding_Debt", F.col("Outstanding_Debt").cast(DecimalType(18, 2)))

    # Credit_Utilization_Ratio
    df = df.withColumn("Credit_Utilization_Ratio", F.col("Credit_Utilization_Ratio").cast(DecimalType(18, 2)))

    # Total_EMI_per_month
    df = df.withColumn("Total_EMI_per_month", F.col("Total_EMI_per_month").cast(DecimalType(18, 2)))

    # Amount_invested_monthly
    df = remove_disallowed_characters(df, "Amount_invested_monthly", pattern=r"_")
    df = df.withColumn("Amount_invested_monthly", F.col("Amount_invested_monthly").cast(DecimalType(18, 2)))

    # Monthly_Balance
    df = remove_disallowed_characters(df, "Monthly_Balance", pattern=r"_")
    df = df.withColumn("Monthly_Balance", F.col("Monthly_Balance").cast(DecimalType(18, 2)))
    
    return df


def cast_string_financial_df(df):
    # Credit_History_Age: parse "X Years and Y Months" into decimal years
    df = df.withColumn(
        "Credit_History_Age",
        (
            F.coalesce(
                F.regexp_extract(F.col("Credit_History_Age"), r"(\d+)\s+Years?", 1).cast("double"),
                F.lit(0.0)
            ) +
            (
                F.coalesce(
                    F.regexp_extract(F.col("Credit_History_Age"), r"(\d+)\s+Months?", 1).cast("double"),
                    F.lit(0.0)
                ) / 12
            )
        ).cast(DecimalType(10, 2))
    )
    
    return df


def cast_categorical_financial_df(df):
    # Type_of_Loan - don't remove duplicates, don't change NULLs
    # remove the "and"
    df = df.withColumn(
        "Type_of_Loan",
        F.regexp_replace(F.col("Type_of_Loan"), r"\s*,?\s*and\s+", ", ")
    )

    # remove random special characters
    df = remove_disallowed_characters(df, "Type_of_Loan", pattern=r"[^A-Za-z,\- ]")

    # standardize spaces
    df = df.withColumn(
        "Type_of_Loan",
        F.trim(F.regexp_replace(F.col("Type_of_Loan"), r"\s+", " "))
    )
    
    # Credit_Mix -> replace "_" with NULL
    df = replace_placeholder_with_null(df, "Credit_Mix")

    # Payment_Behaviour
    df = remove_disallowed_characters(df, "Payment_Behaviour", pattern=r"[^A-Za-z_]")

    # Payment_of_Min_Amount -> convert NM to NULL, Yes/No to boolean
    df = replace_placeholder_with_null(df, "Payment_of_Min_Amount", "NM")
    df = df.withColumn(
        "Payment_of_Min_Amount",
        F.when(F.lower(F.trim(F.col("Payment_of_Min_Amount"))) == "yes", F.lit(True))
         .when(F.lower(F.trim(F.col("Payment_of_Min_Amount"))) == "no", F.lit(False))
         .otherwise(F.lit(None))
    )
    
    return df


def handle_all_negative_numericals_financial(df, list_of_cols):
    for col_name in list_of_cols:
        df = replace_negative_numericals(df, col_name)

    return df

def replace_negative_numericals(df, col_name):
    # replaces any negative values in the given numerical column with 0
    return df.withColumn(
        col_name,
        F.when(F.col(col_name) < 0, F.lit(0)).otherwise(F.col(col_name))
    )
