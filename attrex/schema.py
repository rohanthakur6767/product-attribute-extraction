"""Schema, paths and attribute definitions shared across the package."""

import json
from pathlib import Path
from typing import List

# --- Paths (all resolved relative to the repository root) ---
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SCHEMA_PATH = DATA_DIR / "schema.json"
DATASET_PATH = DATA_DIR / "gold" / "labeled_dataset.jsonl"
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"

# --- Attribute groups ---
# Single-value attributes are handled by the trained ML classifiers.
SINGLE_ATTRS = ["category", "silhouette", "fabric", "neckline", "sleeve", "length"]
# Multi-value / open-vocabulary attributes are handled by the gazetteer layer.
MULTI_ATTRS = ["embellishment", "color"]
ALL_ATTRS = SINGLE_ATTRS + MULTI_ATTRS

# Represents "attribute not present" as a class label (classifiers can't
# predict Python None directly).
NONE_LABEL = "__none__"


def load_schema() -> dict:
    """Load the controlled-vocabulary schema from disk."""
    with open(SCHEMA_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def vocab(attr: str) -> List[str]:
    """Return the controlled vocabulary for an attribute (empty list if open)."""
    values = load_schema()["attributes"][attr]["values"]
    return [] if values == "open" else list(values)
