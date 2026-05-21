import pyspark
import pyspark.sql.functions as F
from datetime import datetime

from utils.bronze.bronze_loans import process_loans_bronze
from utils.bronze.bronze_financials import process_financials_bronze
from utils.bronze.bronze_attributes import process_attributes_bronze
from utils.bronze.bronze_clickstream import process_clickstream_bronze
from utils.silver.silver_utils import generate_first_of_month_dates_snapshot
from utils.silver.silver_loans import process_loans_silver
from utils.silver.silver_financials import process_financials_silver
from utils.silver.silver_attributes import process_attributes_silver
from utils.silver.silver_clickstream import process_clickstream_silver
from utils.gold.gold_tables import build_gold_tables
from utils.gold.gold_feature_label_store import build_gold_feature_label_store


# gets each month's dates between 2 points
def generate_first_of_month_dates(start_date_str, end_date_str):
    start_date = datetime.strptime(start_date_str, "%Y-%m-%d")
    end_date = datetime.strptime(end_date_str, "%Y-%m-%d")
    dates = []
    current = datetime(start_date.year, start_date.month, 1)
    while current <= end_date:
        dates.append(current.strftime("%Y-%m-%d"))
        current = datetime(current.year + (current.month == 12), (current.month % 12) + 1, 1)
    return dates


def main():
    spark = pyspark.sql.SparkSession.builder \
        .appName("loan-default-pipeline") \
        .master("local[*]") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    # We run bronze first
    print("\nReading raw CSVs")

    LOANS_RAW_PATH = "data/lms_loan_daily.csv"
    FINANCIALS_RAW_PATH = "data/features_financials.csv"
    ATTRIBUTES_RAW_PATH = "data/features_attributes.csv"
    CLICKSTREAM_RAW_PATH = "data/feature_clickstream.csv"

    raw_files = {
        "loans": LOANS_RAW_PATH,
        "financials": FINANCIALS_RAW_PATH,
        "attributes": ATTRIBUTES_RAW_PATH,
        "clickstream": CLICKSTREAM_RAW_PATH,
    }


    date_ranges = {}
    for name, path in raw_files.items():
        df = spark.read.option("header", True).csv(path)
        row = df.agg(F.min("snapshot_date"), F.max("snapshot_date")).collect()[0]
        date_ranges[name] = (row[0], row[1])

    dates_loans = generate_first_of_month_dates(*date_ranges["loans"])
    dates_financials = generate_first_of_month_dates(*date_ranges["financials"])
    dates_attributes = generate_first_of_month_dates(*date_ranges["attributes"])
    dates_clickstream = generate_first_of_month_dates(*date_ranges["clickstream"])

    print("Bronze Layer")
    # all the hardcoded file paths are here
    BRONZE_LOANS_DIR = "datamart/bronze/lms-loans"
    BRONZE_FINANCIALS_DIR = "datamart/bronze/feature-financials"
    BRONZE_ATTRIBUTES_DIR = "datamart/bronze/feature-attributes"
    BRONZE_CLICKSTREAM_DIR = "datamart/bronze/feature-clickstream"

    # start saving information to bronze
    print("Loan repayment data going from Raw to Bronze")
    for date_str in dates_loans:
        process_loans_bronze(date_str, BRONZE_LOANS_DIR, LOANS_RAW_PATH, spark)

    print("Financial features going from Raw to Bronze")
    for date_str in dates_financials:
        process_financials_bronze(date_str, BRONZE_FINANCIALS_DIR, FINANCIALS_RAW_PATH, spark)

    print("Customer attributes going from Raw to Bronze")
    for date_str in dates_attributes:
        process_attributes_bronze(date_str, BRONZE_ATTRIBUTES_DIR, ATTRIBUTES_RAW_PATH, spark)

    print("Clickstream features going from Raw to Bronze")
    for date_str in dates_clickstream:
        process_clickstream_bronze(date_str, BRONZE_CLICKSTREAM_DIR, CLICKSTREAM_RAW_PATH, spark)

    # silver is more involved which is why i abstracted it away. Each function does its own cleaning and preprocessing
    print("\nSilver Layer")

    SILVER_LOANS_DIR = "datamart/silver/silver_daily_loan_directory"
    SILVER_FINANCIALS_DIR = "datamart/silver/silver_financials_directory"
    SILVER_ATTRIBUTES_DIR = "datamart/silver/silver_attributes_directory"
    SILVER_CLICKSTREAM_DIR = "datamart/silver/silver_clickstream_directory"

    print("Loan repayment data going from Bronze to Silver")
    for date_str in dates_loans:
        process_loans_silver(date_str, BRONZE_LOANS_DIR, SILVER_LOANS_DIR, spark)

    print("Financial features going from Bronze to Silver")
    for date_str in dates_financials:
        process_financials_silver(date_str, BRONZE_FINANCIALS_DIR, SILVER_FINANCIALS_DIR, spark)

    print("Customer attributes going from Bronze to Silver")
    for date_str in dates_attributes:
        process_attributes_silver(date_str, BRONZE_ATTRIBUTES_DIR, SILVER_ATTRIBUTES_DIR, spark)

    print("Clickstream features going from Bronze to Silver")
    for date_str in dates_clickstream:
        process_clickstream_silver(date_str, BRONZE_CLICKSTREAM_DIR, SILVER_CLICKSTREAM_DIR, spark)

    # Gold table means we build a table and then perform OHE and dropping
    print("\nGold Layer")

    all_loans_snapshots = generate_first_of_month_dates_snapshot(*date_ranges["loans"])
    all_financials_snapshots = generate_first_of_month_dates_snapshot(*date_ranges["financials"])
    all_attributes_snapshots = generate_first_of_month_dates_snapshot(*date_ranges["attributes"])
    all_clickstream_snapshots = generate_first_of_month_dates_snapshot(*date_ranges["clickstream"])

    GOLD_TABLE_DIR = "datamart/gold/gold-table"
    GOLD_FEATURE_STORE_DIR = "datamart/gold/feature-store"
    GOLD_LABEL_STORE_DIR = "datamart/gold/label-store"

    silver_dirs = [SILVER_LOANS_DIR, SILVER_FINANCIALS_DIR, SILVER_ATTRIBUTES_DIR, SILVER_CLICKSTREAM_DIR]

    print("Joining all Silver tables into Gold table")
    df_features = build_gold_tables(
        all_loans_snapshots, all_financials_snapshots,
        all_attributes_snapshots, all_clickstream_snapshots,
        silver_dirs, GOLD_TABLE_DIR, spark
    )

    print("Building feature store and label store from Gold table")
    build_gold_feature_label_store(
        df_features, SILVER_LOANS_DIR, all_loans_snapshots,
        GOLD_FEATURE_STORE_DIR, GOLD_LABEL_STORE_DIR, spark
    )

    print("\nPipeline complete")
    spark.stop()


if __name__ == "__main__":
    main()
