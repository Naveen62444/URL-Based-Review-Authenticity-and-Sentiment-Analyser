"""Refactored PySpark sentiment pipeline based on the original CN7030 work.

The key rule is that every learned preprocessing stage is fit on training data
and then reused unchanged on validation/test data.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from pyspark.ml import Pipeline
from pyspark.ml.classification import LinearSVC, LogisticRegression, NaiveBayes
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.feature import HashingTF, IDF, RegexTokenizer, StopWordsRemover
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from data_validation import validate_dataset


@dataclass(frozen=True)
class SentimentConfig:
    num_features: int = 1 << 18  # 262,144 hashed features instead of the original 1,000
    min_token_length: int = 2
    sample_fraction: float = 1.0
    seed: int = 42


def prepare_frame(df: DataFrame) -> DataFrame:
    """Normalise columns and map original Amazon labels 1/2 -> 0.0/1.0."""
    return (
        df.select("review_text", "class_index")
        .dropna(subset=["review_text", "class_index"])
        .withColumn("review_text", F.trim(F.col("review_text")))
        .filter(F.length("review_text") > 0)
        .filter(F.col("class_index").isin(1, 2))
        .withColumn(
            "label",
            F.when(F.col("class_index") == 2, F.lit(1.0)).otherwise(F.lit(0.0)),
        )
    )


def text_stages(config: SentimentConfig):
    # RegexTokenizer tokenises and lowercases without deleting all punctuation up front.
    tokenizer = RegexTokenizer(
        inputCol="review_text",
        outputCol="tokens",
        pattern=r"[^A-Za-z0-9']+",
        gaps=True,
        toLowercase=True,
        minTokenLength=config.min_token_length,
    )
    remover = StopWordsRemover(inputCol="tokens", outputCol="filtered_tokens")
    hashing = HashingTF(
        inputCol="filtered_tokens",
        outputCol="tf",
        numFeatures=config.num_features,
    )
    idf = IDF(inputCol="tf", outputCol="features")
    return [tokenizer, remover, hashing, idf]


def classifier(name: str):
    name = name.lower()
    if name == "logistic":
        return LogisticRegression(
            featuresCol="features",
            labelCol="label",
            maxIter=100,
            regParam=0.01,
            elasticNetParam=0.0,
        )
    if name == "svm":
        return LinearSVC(
            featuresCol="features",
            labelCol="label",
            maxIter=100,
            regParam=0.01,
        )
    if name == "naive_bayes":
        return NaiveBayes(featuresCol="features", labelCol="label", smoothing=1.0)
    raise ValueError(f"Unknown model: {name}")


def build_pipeline(name: str, config: SentimentConfig) -> Pipeline:
    return Pipeline(stages=[*text_stages(config), classifier(name)])


def evaluate(predictions: DataFrame) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    for metric in ("accuracy", "weightedPrecision", "weightedRecall", "f1"):
        evaluator = MulticlassClassificationEvaluator(
            labelCol="label", predictionCol="prediction", metricName=metric
        )
        metrics[metric] = evaluator.evaluate(predictions)

    # Logistic Regression and LinearSVC expose rawPrediction for ROC evaluation.
    if "rawPrediction" in predictions.columns:
        auc = BinaryClassificationEvaluator(
            labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
        )
        metrics["roc_auc"] = auc.evaluate(predictions)
    return metrics


def run_experiment(train_df: DataFrame, test_df: DataFrame, model_name: str, config: SentimentConfig):
    if not 0 < config.sample_fraction <= 1:
        raise ValueError("sample_fraction must be greater than 0 and at most 1")
    if config.num_features < 2:
        raise ValueError("num_features must be at least 2")
    validate_dataset(train_df, "training dataset")
    validate_dataset(test_df, "test dataset")
    train = prepare_frame(train_df)
    test = prepare_frame(test_df)
    if config.sample_fraction < 1.0:
        train = train.sample(False, config.sample_fraction, config.seed)

    # IMPORTANT: fit once on TRAIN only. The fitted IDF is reused on test automatically.
    model = build_pipeline(model_name, config).fit(train)
    predictions = model.transform(test).cache()
    if predictions.limit(1).count() == 0:
        raise RuntimeError("The fitted pipeline produced no test predictions")
    metrics = evaluate(predictions)
    return model, predictions, metrics
