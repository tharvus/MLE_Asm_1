import os
import pyspark
import pyspark.sql.functions as F

from pyspark.sql.functions import col
from pyspark.sql.types import IntegerType
from functools import reduce


def build_gold_feature_label_store(df_features, silver_loans_dir, loans_dates, gold_final_features_dir, gold_label_dir, spark):
    # load all silver loan snapshots. Label = 1 if any post-application
    # installment has overdue_amt > 0, else 0.
    loans_dfs = []
    for snapshot_date_str in loans_dates:
        loans_path = silver_loans_dir + "/" + f"silver-loan-daily{snapshot_date_str.replace('-', '_')}.parquet"
        loans_dfs.append(spark.read.parquet(loans_path))
    df_loans_all = reduce(lambda a, b: a.unionByName(b), loans_dfs)

    df_label = (
        df_loans_all
        .filter((F.col("mob") >= 1) & (F.col("mob") <= 6))
        .groupBy("loan_id")
        .agg(F.max(F.when(F.col("dpd") >= 30, 1).otherwise(0)).alias("label"))
    )

    df = df_features

    # Payment_of_Min_Amount is BooleanType from silver — cast to int (1/0)
    df = df.withColumn("Payment_of_Min_Amount", F.col("Payment_of_Min_Amount").cast(IntegerType()))

    # OHE: Occupation, Credit_Mix, Payment_Behaviour
    for col_name in ["Occupation", "Credit_Mix", "Payment_Behaviour"]:
        distinct_vals = [
            row[col_name] for row in df.select(col_name).distinct().collect()
            if row[col_name] is not None
        ]
        for val in distinct_vals:
            safe_name = f"{col_name}_{val}".replace(" ", "_").replace("-", "_").replace("/", "_")
            df = df.withColumn(safe_name, F.when(F.col(col_name) == val, 1).otherwise(0))
        df = df.drop(col_name)

    # Multi-hot encode Type_of_Loan: split on comma, one binary column per loan type.
    # Null rows get 0 across all columns.
    loan_type_vals = [
        row["loan_type"]
        for row in (
            df.select(F.explode(F.split(F.col("Type_of_Loan"), ",")).alias("loan_type"))
              .select(F.trim(F.col("loan_type")).alias("loan_type"))
              .filter(F.col("loan_type").isNotNull() & (F.col("loan_type") != ""))
              .distinct()
              .collect()
        )
    ]
    print(f"Distinct loan types ({len(loan_type_vals)}): {loan_type_vals}")
    for loan_type in loan_type_vals:
        safe_name = "Type_of_Loan_" + loan_type.strip().replace(" ", "_").replace("-", "_")
        df = df.withColumn(
            safe_name,
            F.when(F.col("Type_of_Loan").contains(loan_type.strip()), 1).otherwise(0)
        )
    df = df.drop("Type_of_Loan")

    # Drop columns not useful for ML at application time (installment_num=0 means
    # paid_amt=0, overdue_amt=0, dpd=0, mob=0 for every row)
    # based on the way we joined a lot of these columns will have a fixed value
    cols_to_drop = [
        "installment_num",     # always 0
        "ingestion_timestamp",
        "loan_start_date",
        "first_missed_date",   # always null at application
        "mob",                 # always 0
        "installments_missed", # always 0
        "paid_amt",            # always 0
        "overdue_amt",         # always 0
        "balance",             # equals loan_amt
        "dpd",                 # always 0
    ]
    df = df.drop(*[c for c in cols_to_drop if c in df.columns])

    # show null counts per column -< we dont want to drop something important
    print(f"Rows before dropna: {df.count()}")
    null_counts = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns])
    null_counts.show(vertical=True, truncate=False)
    df = df.dropna()

    # save feature store
    os.makedirs(gold_final_features_dir, exist_ok=True)
    df.write.mode("overwrite").partitionBy("snapshot_date").parquet(gold_final_features_dir)
    print(f"Feature store saved: {gold_final_features_dir}, rows: {df.count()}")

    # save label store
    os.makedirs(gold_label_dir, exist_ok=True)
    df_label.write.mode("overwrite").parquet(gold_label_dir)
    print(f"Label store saved: {gold_label_dir}, rows: {df_label.count()}")

    return df, df_label
