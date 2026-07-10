# Product Attribute Extraction

Convert unstructured apparel product descriptions into structured, filterable
attributes. Given free text like:

> *Floor length chiffon bridesmaid dress with pleated bodice and V neckline in sage and dusty blue*

the system returns:

```json
{
  "category": "bridesmaid dress",
  "silhouette": null,
  "fabric": "chiffon",
  "neckline": "v-neck",
  "sleeve": null,
  "length": "floor length",
  "embellishment": ["pleated bodice"],
  "color": ["sage", "dusty blue"]
}
```

This repository contains the labeled dataset, a trained model, an evaluation
suite, and a REST API - the full pipeline described in the assignment.

---

## Approach

The eight attributes call for two complementary techniques, so the system is a
**hybrid**:

| Layer | Handles | Technique | Why |
|-------|---------|-----------|-----|
| **Lexical layer (gazetteer)** | all attributes | Longest-match phrase dictionary + synonyms, with embellishment-masking before fabric | High precision on in-vocabulary terms; the only viable option for open-ended `color` and multi-value `embellishment` |
| **Trained model** | `category`, `silhouette`, `fabric`, `neckline`, `sleeve`, `length` | One TF-IDF + Logistic Regression classifier per attribute | Fills gaps the dictionary doesn't list, generalizes to novel phrasing, and supplies confidence scores |
| **Normalization** | all | Canonicalize surface forms | `"V neckline"`, `"v neck"` → `v-neck` |

**Decision per single-value attribute:** the gazetteer proposes a value (for
`fabric`, on text with embellishment phrases masked out so trims like
`sequin detail` aren't read as the material); if it matches, use it; otherwise
the trained classifier fills the gap. `color` and `embellishment` are always
gazetteer-extracted. The evaluation quantifies exactly what each layer
contributes.

### Why classical ML and not a fine-tuned transformer?

With ~55 labeled rows, a large transformer overfits and is far harder to
reproduce. On short, template-like apparel text with closed vocabularies,
TF-IDF + linear models are the honest, correct choice - they train in seconds,
need no GPU, and are fully deterministic. The transformer path becomes worthwhile
once the dataset grows (see [Scaling up](#scaling-up)).

---

## Project structure

```
attrex/                 # the package
  schema.py             # attribute groups, paths, controlled vocabulary loader
  normalize.py          # text cleaning / canonicalization
  gazetteer.py          # phrase matching for color, embellishment, fallback
  model.py              # per-attribute TF-IDF + logistic-regression classifiers
  pipeline.py           # Extractor (hybrid) + RuleBasedExtractor (baseline)
  dataset.py            # dataset loader + fixed train/test split
  train.py              # `python -m attrex.train`
  evaluate.py           # `python -m attrex.evaluate`
  api.py                # FastAPI app (POST /extract)
data/
  schema.json           # controlled vocabulary per attribute
  gold/labeled_dataset.jsonl   # 55 hand-labeled examples
docs/
  TAXONOMY.md           # labeling rules (how ambiguous cases are resolved)
  EVALUATION.md         # generated metrics + failure analysis
  DEMO.md               # demo-recording script
scripts/demo.py         # run the model over the brief's sample inputs
tests/test_pipeline.py  # unit + API tests
```

---

## Quickstart

```bash
# 1. Install dependencies (use a virtualenv if you like)
pip install -r requirements.txt

# 2. Train the model  (writes models/attr_models.joblib)
python -m attrex.train

# 3. Evaluate on the held-out test set (writes docs/EVALUATION.md)
python -m attrex.evaluate

# 4. Serve the API
uvicorn attrex.api:app --reload
#    -> interactive docs at http://127.0.0.1:8000/docs

# 5. Run the tests
pytest -q
```

On systems with `make`: `make install && make train && make evaluate && make test`.

---

## API

### `POST /extract`

Request:

```json
{ "text": "Off shoulder satin ball gown with corset bodice and sweep train in royal navy" }
```

Response:

```json
{
  "text": "Off shoulder satin ball gown with corset bodice and sweep train in royal navy",
  "attributes": {
    "category": null,
    "silhouette": "ball gown",
    "fabric": "satin",
    "neckline": "off-shoulder",
    "sleeve": null,
    "length": null,
    "embellishment": ["corset bodice", "sweep train"],
    "color": ["royal navy"]
  },
  "confidence": { "category": 0.44, "silhouette": 0.81, "fabric": 0.97, "...": 1.0 },
  "model_version": "1.0.0"
}
```

Try it from the command line:

```bash
curl -X POST http://127.0.0.1:8000/extract \
  -H "Content-Type: application/json" \
  -d '{"text":"Lace mermaid wedding dress with long sleeves and scalloped hem"}'
```

`GET /health` returns a liveness check. Absent attributes are returned as `null`
(single-value) or `[]` (multi-value) - the API never invents a value.

---

## Dataset

- **55 labeled descriptions** in [`data/gold/labeled_dataset.jsonl`](data/gold/labeled_dataset.jsonl)
  (assignment requires ≥ 50). IDs 1-10 are the brief's own samples, labeled.
- Controlled vocabulary in [`data/schema.json`](data/schema.json).
- Labeling rules - how ambiguous cases (`ball gown`, `sequin`, trains, strapless)
  are resolved - in [`docs/TAXONOMY.md`](docs/TAXONOMY.md).
- `null` / `[]` are first-class labels: attributes are only tagged when the text
  states them, so the model learns to abstain rather than hallucinate.

---

## Evaluation

Metrics are regenerated on every `python -m attrex.evaluate` run into
[`docs/EVALUATION.md`](docs/EVALUATION.md), covering attribute-level accuracy,
precision/recall/F1 per attribute, overall micro-F1, exact-record match, a
three-way system comparison, and a failure-case analysis with examples.

### Results snapshot

| System | Overall F1 | Exact-record |
|--------|-----------|--------------|
| Naive baseline (gazetteer only) | 98.4% | 88.2% |
| Trained model only (no lexicon) | 65.3% | 5.9% |
| **Hybrid** | **100%** held-out · **98.1% ± 1.6%** (5-fold CV) | **100%** held-out |

A single 17-row test split is small, so a 5-fold cross-validation over all 55
rows is also reported as the trustworthy figure. Honest reading: on this
in-domain data the vocabulary appears almost verbatim, so the lexical layer is
already strong; the ~38-row classifiers are high-precision / low-recall alone;
the hybrid combines them and adds fabric-masking to win outright.

### Common failure cases (summary)

1. **Out-of-vocabulary values** - with ~38 training rows, values unseen in
   training can't be predicted; the model abstains. The main lever is more data.
2. **Taxonomy ambiguity** - `sequin`/`glitter` (fabric vs. embellishment) and
   `ball gown` (category vs. silhouette) are genuinely ambiguous; resolved by
   fixed rules in `TAXONOMY.md`.
3. **Implied attributes** - a mermaid gown is usually floor-length but the text
   may not say so; the model correctly abstains, which strict recall penalizes.

---

## Scaling up

Clear upgrade path as more data arrives:

1. **LLM-assisted augmentation** - use an LLM to expand the 55 gold rows to
   several hundred labeled examples (kept separate from the test set) to close
   the out-of-vocabulary gap.
2. **Transformer backbone** - swap the TF-IDF classifiers for a fine-tuned
   `distilbert`-style encoder with per-attribute heads once there are enough rows
   to avoid overfitting.
3. **LLM extractor as a ceiling** - a structured-output LLM call as an optional
   high-accuracy path and as an upper bound in the evaluation.

The pipeline is deliberately modular (`model.py` is swappable without touching
`api.py` or `evaluate.py`) so these are drop-in changes.

---

## Deliverables map

| Assignment requirement | Where |
|------------------------|-------|
| Labeled dataset (≥ 50) | `data/gold/labeled_dataset.jsonl` (55 rows) |
| Trained model | `attrex/model.py`, `attrex/train.py` |
| `POST /extract` API | `attrex/api.py` |
| Evaluation (accuracy + F1 + failures) | `attrex/evaluate.py` → `docs/EVALUATION.md` |
| Documentation | this README + `docs/TAXONOMY.md` |
| Demo recording | script in `docs/DEMO.md` |
