# ReviewGuard

ReviewGuard is a project I am building around online reviews, natural language processing and machine learning.

The idea grew from my MSc Amazon review sentiment-analysis project. That work used 3.6 million training reviews and 400,000 test reviews. The first version focused on a straightforward question: is a review positive or negative?

While going back through the project, I became interested in another problem. When people shop online, reviews can be repetitive, overly promotional, inconsistent with the star rating or posted in unusual patterns. ReviewGuard is my attempt to explore those signals without pretending that a model can definitively prove that an individual review is fake.

The eventual goal is to let a user paste review text, upload a CSV, or enter a URL from a supported product/review page. ReviewGuard would analyse sentiment, similarity and other available patterns, then explain what it found.

## Where the project started

The original PySpark workflow was:

```text
Amazon reviews
      ↓
Text cleaning
      ↓
Tokenisation
      ↓
Stop-word removal
      ↓
HashingTF
      ↓
TF-IDF
      ↓
Machine-learning model
      ↓
Sentiment prediction
```

Original recorded results:

| Model | Accuracy | ROC AUC |
|---|---:|---:|
| Linear SVC | 76.11% | 0.8373 |
| Logistic Regression | 76.06% | 0.8377 |
| Naive Bayes | 73.94% | Not recorded |

These results are the baseline. I will only replace them when I rerun the refactored pipeline on the same held-out test set.

## What I found when reviewing the old code

I am not uploading the coursework unchanged. The review identified several areas to correct:

- The original experiment sampled only 5% of the 3.6 million training records.
- `HashingTF` used 1,000 feature buckets, which is small for a corpus of this size.
- IDF was fitted separately on the training and test samples.
- `StringIndexer` was fitted separately on training and testing data.
- Preprocessing and model training were spread across notebook cells instead of a reproducible pipeline.
- Evaluation should consistently report accuracy, F1, precision, recall and ROC AUC.

The refactored implementation fits one Spark ML pipeline on training data only and reuses that fitted pipeline on unseen data.

```text
Training data
      ↓
Fit tokenisation + TF-IDF + classifier
      ↓
One fitted Spark pipeline
      ↓
Transform held-out test data
```

## What ReviewGuard should eventually do

A user should be able to:

- paste a review;
- upload a CSV containing reviews;
- enter a URL from a supported product/review page;
- view sentiment results;
- find exact and near-duplicate reviews;
- compare written sentiment with the star rating;
- inspect unusual review clusters and timing patterns where metadata is available;
- see why something was flagged.

The output will use careful wording:

- **Lower risk** — no strong suspicious pattern detected;
- **Needs review** — some unusual signals detected;
- **Higher risk** — several unusual signals detected.

ReviewGuard should say that a review contains patterns worth investigating, not that it has proven a person wrote a fake review.

## URL analysis

The URL feature will use an allowlist of supported websites and a separate adapter for each source.

```text
Supported URL
      ↓
Validate scheme and hostname
      ↓
Reject private/local destinations
      ↓
Select website adapter
      ↓
Extract permitted review fields
      ↓
Normalise reviews
      ↓
Run analysis
```

The backend will not blindly fetch arbitrary URLs. This is important for platform rules and for reducing Server-Side Request Forgery (SSRF) risk.

## Repository structure

```text
.
├── legacy/
│   └── original_cn7030_coursework.ipynb
├── src/
│   ├── sentiment_pipeline.py
│   ├── train_sentiment.py
│   ├── review_features.py
│   └── data_validation.py
├── tests/
│   ├── test_review_features.py
│   └── test_data_validation.py
├── docs/
│   └── IMPROVEMENT_PLAN.md
├── requirements.txt
├── .gitignore
└── README.md
```

The original notebook is preserved under `legacy/` for project history. The active implementation lives under `src/`.

## Running the refactored sentiment pipeline

The training and test CSV files are not stored in GitHub.

Expected columns:

```text
review_text
class_index
```

Install dependencies:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Run an experiment:

```bash
python src/train_sentiment.py \
  --train path/to/train.csv \
  --test path/to/test.csv \
  --model logistic \
  --sample-fraction 0.10 \
  --num-features 262144
```

Start with a smaller fraction while checking the pipeline. Use the untouched 400,000-review test set only for controlled final comparisons.

## Improvement experiments

I plan to test changes one at a time so I can measure what actually helps:

1. Reproduce the original baseline.
2. Increase the TF feature space from 1,000 to 262,144.
3. Train on 10%, 25%, 50% and 100% of the training set where resources allow.
4. Tune Logistic Regression regularisation.
5. Tune Linear SVC regularisation and iterations.
6. Test review title plus review text.
7. Explore word and character n-grams.
8. Compare accuracy, F1, precision, recall, ROC AUC, runtime and memory.

I will not claim better accuracy until the result has been measured against the same held-out test data.

## Project checklist

### Original project

- [x] Process 3.6 million training reviews with PySpark
- [x] Evaluate on 400,000 test reviews
- [x] Build TF-IDF text features
- [x] Train Linear SVC
- [x] Train Logistic Regression
- [x] Train Naive Bayes
- [x] Record the original model results
- [x] Preserve the original MSc notebook under `legacy/`

### Refactoring and error prevention

- [x] Move preprocessing and training into reusable Python modules
- [x] Fit IDF on training data only
- [x] Reuse the fitted pipeline on test data
- [x] Replace separate train/test label indexers with deterministic label mapping
- [x] Validate required dataset columns
- [x] Reject empty or invalid datasets before training
- [x] Validate class labels before training
- [x] Add command-line argument validation
- [x] Add clear error messages and non-zero exit codes
- [x] Add unit tests for transparent review features
- [x] Add unit tests for dataset validation
- [ ] Add Spark integration tests
- [ ] Add logging to a timestamped experiment file
- [ ] Save trained pipeline models and metadata
- [ ] Add automated formatting and linting
- [ ] Add GitHub Actions test workflow

### Accuracy and model experiments

- [ ] Reproduce the original 76.11% Linear SVC baseline
- [ ] Compare 1,000 vs 262,144 HashingTF features
- [ ] Compare 5%, 10%, 25%, 50% and 100% training fractions
- [ ] Tune Logistic Regression `regParam`
- [ ] Tune Linear SVC `regParam` and `maxIter`
- [ ] Test review title plus review text
- [ ] Test word n-grams
- [ ] Test character n-grams
- [ ] Compare F1, precision, recall and ROC AUC
- [ ] Record runtime and memory trade-offs
- [ ] Publish a reproducible experiment table

### ReviewGuard authenticity work

- [ ] Find a suitable labelled deceptive-review dataset
- [ ] Document dataset provenance and limitations
- [ ] Establish an interpretable authenticity baseline
- [ ] Add exact duplicate detection
- [ ] Add TF-IDF cosine similarity
- [ ] Add rating-versus-text consistency features
- [ ] Add lexical and promotional-language features
- [ ] Explore sentence embeddings
- [ ] Explore review clustering and anomaly detection
- [ ] Produce lower-risk / needs-review / higher-risk outputs
- [ ] Explain which signals influenced each result

### Application and URL support

- [ ] Build FastAPI backend
- [ ] Add single-review input
- [ ] Add CSV upload
- [ ] Validate URL scheme and hostname
- [ ] Block private, loopback and link-local addresses
- [ ] Add supported-domain allowlist
- [ ] Add safe redirect validation
- [ ] Build the first website-specific adapter
- [ ] Normalise extracted reviews into one internal schema
- [ ] Build the ReviewGuard dashboard
- [ ] Add user-friendly errors for unsupported websites
- [ ] Add browser-extension proof of concept

## Current limitations

- The current implemented model is a sentiment classifier, not an authenticity classifier.
- Sentiment labels cannot be reused as genuine/fake labels.
- Models may identify suspicious patterns but cannot prove fraud.
- URL support will be limited to deliberately supported sources.
- The raw Amazon dataset is not included in this repository.

## Why I am continuing with it

I do not want the original work to remain as coursework in one notebook. ReviewGuard gives me a reason to improve the ML pipeline and build the parts around it: modular code, validation, tests, APIs, URL security, explainable outputs and a usable interface.

The repository will change as I run experiments and replace assumptions with measured results.

## Author

**Naveen Pilla**  
Graduate Software Engineer & AI Engineer

- [GitHub](https://github.com/Naveen62444)
- [LinkedIn](https://www.linkedin.com/in/naveenpillauk/)
- [Email](mailto:pillanaveen62444@outlook.com)
