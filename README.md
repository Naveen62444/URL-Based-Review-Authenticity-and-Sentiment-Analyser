# ReviewGuard

ReviewGuard is a project I'm currently developing around online reviews, NLP and machine learning.

The idea came from one of my MSc projects where I worked with a large Amazon reviews dataset. That project was mainly about sentiment analysis, but after spending time working with millions of reviews, I started becoming interested in a different question:

**Can we spot reviews that look unusual or suspicious, rather than only deciding whether they are positive or negative?**

That's what I'm trying to explore with ReviewGuard.

---

## How it started

The original project was part of my MSc Artificial Intelligence and Data Science work.

I was working with:

- 3.6 million training reviews
- 400,000 test reviews
- roughly 4 million reviews overall

Because of the size of the dataset, I used PySpark rather than trying to process everything as a normal small Pandas dataset.

My original pipeline was roughly:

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

I tested three models:

| Model | Accuracy | ROC AUC |
|---|---:|---:|
| Linear SVC | 76.11% | 0.8373 |
| Logistic Regression | 76.06% | 0.8377 |
| Naive Bayes | 73.94% | — |

Linear SVC gave me the best recorded accuracy, although Logistic Regression had a slightly better ROC AUC.

At that point the project was answering:

> Is this review positive or negative?

That was useful, but it made me think about how I personally use reviews.

Before buying something online, I don't just look at the average rating. I normally read a few reviews and try to work out whether they actually sound believable.

Sometimes you see reviews such as:

```text
"Amazing product. Highly recommended!"

"Excellent product. Highly recommended!"

"Fantastic product. Highly recommended!"
```

There might be absolutely nothing wrong with them.

But if dozens of reviews use almost the same wording, arrive around the same time or don't match the rating given, I think that's worth looking at.

That's how this project started moving beyond sentiment analysis.

---

## What I want ReviewGuard to do

The idea is fairly simple.

Give ReviewGuard some reviews and let it look for patterns that a person might not notice when reading hundreds or thousands of them.

Eventually I want a user to be able to:

- paste a review;
- upload a CSV of reviews;
- enter a URL from a supported product/review page;
- see the overall sentiment;
- find reviews with very similar wording;
- spot rating and text inconsistencies;
- look for unusual review activity when dates are available;
- understand why the system flagged something.

I don't want ReviewGuard to say:

```text
THIS REVIEW IS FAKE
```

because a machine-learning model can't prove that from text alone.

I'd rather return something like:

```text
Higher Risk

Why?

- similar wording appears in 12 other reviews
- very little product-specific detail
- unusually promotional language
- part of a group of reviews posted within a short period
```

That gives the person using the system information they can actually judge for themselves.

---

## URL analysis

This is one of the parts I'm most interested in building.

Instead of making somebody manually copy hundreds of reviews, I'd like them to eventually be able to paste a supported URL.

For example:

```text
Enter product/review URL:

https://example.com/product/123
```

ReviewGuard would then roughly do this:

```text
URL
 ↓
Validate it
 ↓
Identify the website
 ↓
Check whether I support that website
 ↓
Use the correct review adapter
 ↓
Extract the available reviews
 ↓
Convert them into a common format
 ↓
Run the analysis
 ↓
Show the results
```

I don't plan to make the backend blindly visit any URL a user gives it.

Different sites structure reviews differently and have different access rules. There are also security problems with allowing a server to request arbitrary URLs.

So the plan is to support websites individually.

Something like:

```text
src/
└── adapters/
    ├── base_adapter.py
    ├── site_a_adapter.py
    └── site_b_adapter.py
```

If I haven't built an adapter for a website yet, ReviewGuard should simply say that the site isn't supported.

---

## What I want to analyse

### Similar reviews

One of the first things I want to experiment with is similarity.

For example:

```text
Review A:
"Amazing product. Excellent quality. Highly recommended."

Review B:
"Amazing item. Excellent quality. Highly recommended."
```

Those two sentences are very similar.

That doesn't make them fake, but the similarity could become one feature in the overall analysis.

I'm planning to experiment with:

- TF-IDF cosine similarity
- n-grams
- sentence embeddings
- semantic similarity

---

### Rating vs written review

Another interesting case is when the rating doesn't make sense compared with the actual text.

For example:

```text
★★★★★

"The product broke after two days
and customer service was terrible."
```

The words are negative but the rating is five stars.

ReviewGuard should be able to flag cases like that.

---

### Review language

I also want to look at things such as:

- repeated phrases
- very generic language
- excessive promotional wording
- lexical diversity
- review length
- product-specific detail
- excessive punctuation
- extreme sentiment

None of those should be enough on their own to classify a review.

I'm more interested in what happens when several unusual signals appear together.

---

### Timing

If I have timestamps, I'd also like to look at review activity over time.

For example:

```text
Normal:
10–20 reviews per day

Then suddenly:
400 reviews in two hours
```

That doesn't prove anything either, but it would definitely be worth highlighting.

---

## Sentiment and authenticity are different problems

This is something I want to be clear about.

My original Amazon dataset gives me sentiment labels.

Those labels help answer:

```text
Positive or negative?
```

They do not tell me:

```text
Genuine or deceptive?
```

So I can't simply take my original sentiment model and call it a fake-review detector.

For the authenticity side of ReviewGuard, I need a separate dataset with appropriate labels and a separate model.

The system will eventually look more like:

```text
                  Review
                    |
          +---------+---------+
          |                   |
          v                   v
     Sentiment            Authenticity
       model                 model
          |                   |
          v                   v
 Positive/Negative       Risk signals
          |                   |
          +---------+---------+
                    |
                    v
                Report
```

---

## URL security

Because I'm planning to accept URLs, I also need to think about security.

I don't want somebody to be able to give the backend something like:

```text
http://localhost
```

or:

```text
http://127.0.0.1
```

and make my server request internal resources.

So URL validation will need to check things such as:

- HTTP/HTTPS only
- valid hostname
- supported domain
- private/local IP ranges
- redirects
- unsupported protocols

This is one of the reasons I'm using a supported-site approach instead of trying to support every website from day one.

---

## What I've already used

From the original project:

- Python
- PySpark
- Apache Spark ML
- Pandas
- NLP
- HashingTF
- TF-IDF
- Linear SVC
- Logistic Regression
- Naive Bayes
- Scikit-learn
- Jupyter Notebook
- Git
- GitHub

## What I'm planning to add

As ReviewGuard develops, I want to explore:

- FastAPI
- REST APIs
- sentence transformers
- semantic similarity
- anomaly detection
- automated testing
- website-specific adapters
- a web interface

I'm keeping these separate because I don't want to say I've implemented something until I've actually built it.

---

## Current direction

Right now my priorities are:

- [x] Complete the original Amazon sentiment-analysis project
- [x] Process the large Amazon review dataset with PySpark
- [x] Compare multiple models
- [ ] Clean and refactor the original notebook
- [ ] Improve the training/testing pipeline
- [ ] Find a suitable labelled deceptive-review dataset
- [ ] Build a simple authenticity baseline
- [ ] Add duplicate/similar review detection
- [ ] Add rating/text consistency checks
- [ ] Build URL validation
- [ ] Build the first website adapter
- [ ] Create a FastAPI backend
- [ ] Add CSV upload
- [ ] Build the web interface
- [ ] Create an explainable ReviewGuard dashboard

---

## Why I'm continuing with it

The original sentiment project was useful for learning about big data, NLP and machine learning.

But I don't want to leave it as coursework sitting in a notebook.

I'm using ReviewGuard as a way to push the same idea further and learn more about building an actual application around a machine-learning model.

That means thinking about things I didn't really have to deal with in the original coursework:

- how to structure a larger Python codebase;
- how an API should work;
- how to validate user input;
- how to safely handle URLs;
- how to test individual components;
- how to deal with failures;
- how to explain a model's result;
- and most importantly, whether the final product is actually useful to the person using it.

The project is still in development, and I'm expecting the design to change as I build and test each part.

That's part of the reason I'm putting it on GitHub rather than waiting until everything is finished.

---

## Author

**Naveen Pilla**

Graduate Software Engineer & AI Engineer

- [GitHub](https://github.com/Naveen62444)
- [LinkedIn](https://www.linkedin.com/in/naveenpillauk/)
- [Email](mailto:pillanaveen62444@outlook.com)
