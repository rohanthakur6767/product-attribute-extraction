"""Dataset loading and the train/test split used everywhere in the project."""

import json
from typing import List, Tuple

from sklearn.model_selection import train_test_split

from .schema import DATASET_PATH

# A single, fixed split is used by both training and evaluation so that the
# reported metrics always correspond to the model that was actually trained.
TEST_SIZE = 0.30
SEED = 42


def load_records() -> List[dict]:
    """Read the labeled JSONL dataset into a list of record dicts."""
    with open(DATASET_PATH, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def split_records() -> Tuple[List[dict], List[dict]]:
    """Return a deterministic (train, test) split of the gold dataset."""
    records = load_records()
    train, test = train_test_split(records, test_size=TEST_SIZE, random_state=SEED)
    return train, test
