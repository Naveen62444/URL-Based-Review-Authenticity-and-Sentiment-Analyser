"""Dataset checks used before a Spark experiment starts."""
from __future__ import annotations
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

REQUIRED_COLUMNS={"review_text","class_index"}
VALID_LABELS={1,2}


def validate_dataset(df: DataFrame, dataset_name: str) -> None:
    missing=REQUIRED_COLUMNS-set(df.columns)
    if missing:
        raise ValueError(f"{dataset_name} is missing required columns: {sorted(missing)}")
    if df.limit(1).count()==0:
        raise ValueError(f"{dataset_name} is empty")
    invalid=(df.filter(~F.col("class_index").isin(*VALID_LABELS)).limit(1).count())
    if invalid:
        raise ValueError(f"{dataset_name} contains labels outside {sorted(VALID_LABELS)}")
    usable=(df.filter(F.col("review_text").isNotNull() & (F.length(F.trim("review_text"))>0)).limit(1).count())
    if not usable:
        raise ValueError(f"{dataset_name} has no non-empty review text")
