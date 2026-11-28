"""Early ReviewGuard authenticity-risk features (model-independent)."""
import re
from collections import Counter

PROMOTIONAL_TERMS={"amazing","perfect","excellent","best","must","recommended"}

def transparent_text_features(text: str) -> dict[str,float]:
    tokens=re.findall(r"[A-Za-z0-9']+",(text or '').lower())
    total=max(len(tokens),1)
    counts=Counter(tokens)
    return {
        'word_count': float(len(tokens)),
        'lexical_diversity': len(counts)/total,
        'repeat_ratio': sum(max(0,n-1) for n in counts.values())/total,
        'promotional_term_ratio': sum(counts[t] for t in PROMOTIONAL_TERMS)/total,
        'exclamation_count': float((text or '').count('!')),
        'question_count': float((text or '').count('?')),
    }
