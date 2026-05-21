import pyspark
import pyspark.sql.functions as F

from pyspark.sql.functions import col
from pyspark.sql.types import StringType, IntegerType, FloatType, DateType, DecimalType
import datetime
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta

def process_silver_table_loans(snapshot_date_str, bronze_lms_directory, silver_loan_daily_directory, spark):
    # prepare arguments
    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d")
    
    # connect to bronze table
    partition_name = "bronze-loan-daily" + snapshot_date_str.replace('-','_') + '.csv'
    filepath = bronze_lms_directory + "/" + partition_name
    df = spark.read.csv(filepath, header=True, inferSchema=True)
    print('loaded from:', filepath, 'row count:', df.count())

    # clean data: enforce schema / data type
    # Dictionary specifying columns and their desired datatypes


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

    # save silver table - IRL connect to database to write
    partition_name = "silver_loan_daily_" + snapshot_date_str.replace('-','_') + '.parquet'
    filepath = silver_loan_daily_directory + "/" + partition_name
    df.write.mode("overwrite").parquet(filepath)
    # df.toPandas().to_parquet(filepath,
    #           compression='gzip')
    print('saved to:', filepath)
    
    return df

def check_special_chars_anywhere(df, col_name, allowed_chars_pattern=r"A-Za-z0-9\s"):
    pattern = fr"[^{allowed_chars_pattern}]"
    flagged_df = df.filter(
        F.col(col_name).isNotNull() &
        F.col(col_name).rlike(pattern)
    )
    return {
        "column": col_name,
        "special_char_count": flagged_df.count(),
        "flagged_rows_df": flagged_df
    }

def find_numerical_stats(df, col_name):
    stats = df.select(
        F.mean(col_name).alias("mean"),
        F.expr(f"percentile_approx({col_name}, 0.5)").alias("median"),
        F.max(col_name).alias("max"),
        F.min(col_name).alias("min")
    ).collect()[0]

    mode_row = (df.groupBy(col_name).count().orderBy(F.desc("count")).first())

    return {
        "column": col_name,
        "mean": stats["mean"],
        "median": stats["median"],
        "max": stats["max"],
        "mode": stats[0] if mode_row else None,
        "min": stats["min"]
    }
def impute_numerical(df, col_name, value, condition):
    return df.withColumn(
        col_name,
        F.when(condition, F.lit(value)).otherwise(F.col(col_name))
    )

def remove_trailing_pattern(df, col_name, pattern="_"):
    # Removes the entire trailing pattern. If you had abcd_1234, it would make the output abcd
    return df.withColumn(
        col_name,
        F.regexp_replace(F.col(col_name), f"{pattern}.*$", "")
    )

def remove_disallowed_characters(df, col_name, pattern=r"_"):
    # removes all disallowed characters from a string
    return df.withColumn(
        col_name,
        F.regexp_replace(F.col(col_name), pattern, "")
    )

def replace_placeholder_with_null(df, col_name, placeholder="_"):
    return df.withColumn(
        col_name,
        F.when(F.trim(F.col(col_name)) == placeholder, F.lit(None)).otherwise(F.col(col_name))
    )

def apply_column_bounds(df, column_bounds_map):
    for col_name, bounds in column_bounds_map.items():
        min_val = bounds["min"]
        max_val = bounds["max"]
        
        condition = F.lit(False)
        
        if min_val is not None:
            condition = condition | (F.col(col_name) < min_val)
        
        if max_val is not None:
            condition = condition | (F.col(col_name) > max_val)
        
        df = df.withColumn(
            col_name,
            F.when(condition, F.lit(None)).otherwise(F.col(col_name))
        )
    
    return df

def generate_first_of_month_dates_snapshot(start_date_str, end_date_str):
    # used to partition by snapshot
    
    # Convert the date strings to datetime objects
    start_date = datetime.strptime(start_date_str, "%Y-%m-%d")
    end_date = datetime.strptime(end_date_str, "%Y-%m-%d")
    
    # List to store the first of month dates
    first_of_month_dates = []

    # Start from the first of the month of the start_date
    current_date = datetime(start_date.year, start_date.month, 1)

    while current_date <= end_date:
        # Append the date in yyyy-mm-dd format
        first_of_month_dates.append(current_date.strftime("%Y-%m-%d"))
        
        # Move to the first of the next month
        if current_date.month == 12:
            current_date = datetime(current_date.year + 1, 1, 1)
        else:
            current_date = datetime(current_date.year, current_date.month + 1, 1)

    return first_of_month_dates