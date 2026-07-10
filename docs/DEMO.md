# Demo Recording Script

A 2-3 minute screen recording is enough. Use any recorder (Windows: **Win + G**
Game Bar, or OBS / Loom). Suggested flow:

### 0. Intro (15s)
"This is a product attribute extraction pipeline - it turns free-text dress
descriptions into structured JSON. Hybrid design: trained ML classifiers for the
closed-vocabulary attributes, a gazetteer for open ones like color."

### 1. Show the dataset (20s)
Open `data/gold/labeled_dataset.jsonl` - point out 55 labeled examples and the
8 attributes. Open `docs/TAXONOMY.md` briefly to show the labeling rules.

### 2. Train (20s)
```bash
python -m attrex.train
```
Point out one classifier is trained per attribute.

### 3. Evaluate (30s)
```bash
python -m attrex.evaluate
```
Show the printed metrics, then open `docs/EVALUATION.md` and scroll to the
attribute table, the baseline comparison, and the failure-case section.

### 4. Run the API (45s)
```bash
uvicorn attrex.api:app --reload
```
Open http://127.0.0.1:8000/docs, expand **POST /extract**, click *Try it out*,
paste a sample description, and execute. Show the structured JSON response with
confidence scores.

Optionally also run the batch demo over all 10 brief samples:
```bash
python scripts/demo.py
```

### 5. Wrap (15s)
Mention the design choices (why classical ML on 55 rows) and the scaling path
(LLM augmentation → transformer), then end.
