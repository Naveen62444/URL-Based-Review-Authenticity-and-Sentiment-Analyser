# Improvement plan

## Problems in the original notebook that are fixed first

1. **Train/test preprocessing leakage/inconsistency**: the old notebook fits `IDF` independently on the test sample. The refactor fits the full Spark `Pipeline` on training data only and applies the fitted pipeline to test data. cite: original notebook evidence retained in `legacy/`.
2. **Very small feature space**: the old experiment uses `HashingTF(numFeatures=1000)`. Start experiments at 262,144 features and benchmark memory/runtime.
3. **Only 5% of training data used**: the old notebook samples 5% of 3.6M training records (~180k). The refactor defaults to the full training set but lets you sample during development.
4. **Independent label indexing**: the old notebook fits `StringIndexer` separately on train and test. The refactor maps known binary labels deterministically (1 -> 0, 2 -> 1).
5. **Evaluation**: track accuracy, F1, weighted precision/recall and ROC AUC consistently.
6. **One pipeline**: tokenisation, stop-word removal, TF, IDF and classifier now live in one fitted Spark pipeline.

## Accuracy experiments to run

Do not claim an improvement until these experiments are executed on the same held-out test set.

| Experiment | Change | Why |
|---|---|---|
| Baseline | reproduce old 1,000-feature pipeline | comparison |
| A | 262,144 HashingTF features | reduce hash collisions |
| B | full 3.6M training set | use more labelled evidence |
| C | tune Logistic Regression regParam | reduce under/overfitting |
| D | tune LinearSVC regParam/maxIter | stronger margin classifier |
| E | include review title + review text | title may carry sentiment |
| F | word + character n-grams (separate implementation) | capture phrases/spelling emphasis |

Use a validation split or Spark CrossValidator/TrainValidationSplit for tuning. Keep the 400k test set untouched until final evaluation.

## ReviewGuard next layer

Sentiment labels are not authenticity labels. Build fake/deceptive-review detection only after adding a suitable labelled dataset. Start with interpretable features, duplicate similarity, rating/text mismatch, and explainable outputs.
