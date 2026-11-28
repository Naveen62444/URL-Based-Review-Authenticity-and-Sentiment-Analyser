# ReviewGuard

### Review Authenticity & Sentiment Analyser

This project started with my MSc work on sentiment analysis using a large
Amazon reviews dataset containing 3.6 million training reviews and 400,000
test reviews.

The original project was focused on a fairly straightforward question:

**Is a customer review positive or negative?**

While working with the dataset, I became interested in a different problem.

When I shop online, I normally read reviews before buying something, but
sometimes reviews look repetitive, overly promotional or simply don't
match the rating that was given.

That made me wonder:

**Can machine learning help identify reviews or groups of reviews that
contain suspicious patterns?**

ReviewGuard is my attempt to explore that idea.

The aim is not to automatically accuse a reviewer of posting a fake review.
Instead, I want the system to identify unusual patterns, explain why
something was flagged and give the user enough information to make their
own judgement.

---

## What I'm building

The long-term idea is for a user to be able to:

- paste an individual review;
- upload a CSV containing multiple reviews;
- enter a URL from a supported product or review website;
- analyse the overall sentiment of the reviews;
- detect duplicated or very similar review text;
- identify unusual language patterns;
- compare the written sentiment with the star rating;
- detect unusual review activity where timestamps are available;
- see groups of reviews containing similar wording;
- understand why a particular review was flagged.

The output would use three simple categories:

### Lower Risk

No strong suspicious patterns were detected.

### Needs Review

Some unusual patterns were detected and may be worth looking at.

### Higher Risk

Several suspicious patterns were detected.

I deliberately don't want ReviewGuard to simply say:

> "This review is fake."

A machine-learning model cannot prove that by itself.

A more useful result would be:

> "This review contains several unusual patterns that may be worth
> investigating."

---

## Example

Suppose ReviewGuard receives these two reviews:

```text
Review A

"Amazing product. Excellent quality.
Highly recommended."
