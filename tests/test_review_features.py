from src.review_features import transparent_text_features

def test_features_are_finite():
    f=transparent_text_features('Amazing amazing product!!!')
    assert f['word_count']==3.0
    assert 0 <= f['lexical_diversity'] <= 1
    assert f['exclamation_count']==3.0
