"""CLI for reproducible ReviewGuard sentiment experiments."""
from __future__ import annotations
import argparse
import logging
import sys
from pathlib import Path
from pyspark.sql import SparkSession
from sentiment_pipeline import SentimentConfig, run_experiment

logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(levelname)s | %(message)s")
LOG=logging.getLogger("reviewguard")


def existing_file(value: str) -> str:
    path=Path(value)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"File not found: {value}")
    return str(path)


def fraction(value: str) -> float:
    number=float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("sample fraction must be > 0 and <= 1")
    return number


def positive_integer(value: str) -> int:
    number=int(value)
    if number < 2:
        raise argparse.ArgumentTypeError("num features must be at least 2")
    return number


def parse_args():
    parser=argparse.ArgumentParser(description="Train and evaluate ReviewGuard sentiment baseline")
    parser.add_argument("--train",required=True,type=existing_file)
    parser.add_argument("--test",required=True,type=existing_file)
    parser.add_argument("--model",choices=["logistic","svm","naive_bayes"],default="logistic")
    parser.add_argument("--sample-fraction",type=fraction,default=1.0)
    parser.add_argument("--num-features",type=positive_integer,default=1<<18)
    return parser.parse_args()


def main() -> int:
    args=parse_args()
    spark=None
    try:
        spark=(SparkSession.builder.appName("ReviewGuardSentiment").getOrCreate())
        LOG.info("Reading training data from %s",args.train)
        train=spark.read.option("header",True).option("inferSchema",True).csv(args.train)
        LOG.info("Reading test data from %s",args.test)
        test=spark.read.option("header",True).option("inferSchema",True).csv(args.test)
        config=SentimentConfig(num_features=args.num_features,sample_fraction=args.sample_fraction)
        _,_,metrics=run_experiment(train,test,args.model,config)
        print("\nReviewGuard sentiment experiment")
        print(f"model: {args.model}")
        print(f"sample_fraction: {args.sample_fraction}")
        print(f"num_features: {args.num_features}")
        for name,value in sorted(metrics.items()): print(f"{name}: {value:.6f}")
        return 0
    except Exception as exc:
        LOG.exception("Experiment failed: %s",exc)
        return 1
    finally:
        if spark is not None: spark.stop()

if __name__=="__main__": sys.exit(main())
