"""Per-attribute classifiers: word 1-2 gram TF-IDF + logistic regression.

A config sweep on the fixed split showed char n-grams and class_weight="balanced"
both hurt on this small dataset (balancing made the model over-predict rare
classes), so we keep plain word n-grams, which map tokens like "chiffon" to
labels directly.
"""

from typing import Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_estimator() -> Pipeline:
    """Untrained classifier pipeline for one attribute."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1)),
        ("clf", LogisticRegression(max_iter=2000, C=1.0)),
    ])


def train_single_attr_models(
    texts: List[str], labels_by_attr: Dict[str, List[str]]
) -> Dict[str, Pipeline]:
    """Fit one classifier per single-value attribute (labels use the NONE sentinel)."""
    models: Dict[str, Pipeline] = {}
    for attr, labels in labels_by_attr.items():
        estimator = build_estimator()
        estimator.fit(texts, labels)
        models[attr] = estimator
    return models
