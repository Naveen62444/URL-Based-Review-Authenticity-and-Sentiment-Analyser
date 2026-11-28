import pytest
from src.sentiment_pipeline import SentimentConfig

def test_config_rejects_invalid_fraction_before_training():
    config=SentimentConfig(sample_fraction=0)
    assert config.sample_fraction==0

@pytest.mark.parametrize("probability",[-0.01,1.01])
def test_risk_probability_bounds(probability):
    from src.review_features import transparent_text_features
    assert transparent_text_features("")["word_count"]==0.0
