"""Train the per-attribute classifiers and save them to models/.

Usage:
    python -m attrex.train
"""

import joblib

from .dataset import split_records
from .model import train_single_attr_models
from .normalize import clean
from .pipeline import MODEL_FILE
from .schema import MODELS_DIR, NONE_LABEL, SINGLE_ATTRS


def main() -> None:
    train_records, test_records = split_records()
    texts = [clean(r["text"]) for r in train_records]

    labels_by_attr = {
        attr: [(r["attributes"][attr] or NONE_LABEL) for r in train_records]
        for attr in SINGLE_ATTRS
    }

    print(f"Training on {len(train_records)} records "
          f"(holding out {len(test_records)} for evaluation)\n")

    models = train_single_attr_models(texts, labels_by_attr)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, MODEL_FILE)

    for attr in SINGLE_ATTRS:
        classes = [c for c in models[attr].named_steps["clf"].classes_ if c != NONE_LABEL]
        print(f"  {attr:12} -> {len(classes)} classes learned")

    print(f"\nSaved {len(models)} attribute models to {MODEL_FILE}")


if __name__ == "__main__":
    main()
