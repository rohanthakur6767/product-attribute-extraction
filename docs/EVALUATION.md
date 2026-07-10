# Evaluation Report

Held-out test set: **17 descriptions** (30% of the 55-row gold dataset, fixed seed=42, no synthetic data).

## Headline metrics (hybrid, held-out split)

- **Overall micro-F1:** 100.0% (precision 100.0%, recall 100.0%)
- **Mean attribute accuracy:** 100.0%
- **Exact-record match** (all 8 attributes correct): 100.0%

## Cross-validation (5-fold, all 55 rows)

A single 17-row split is too small to trust on its own, so we also run 5-fold CV, retraining every fold:

- **Overall micro-F1:** 98.1% (± 1.6% across folds)
- **Exact-record match:** 81.8%

## Attribute-level results (held-out split)

| Attribute | Type | Accuracy | Precision | Recall | F1 | CV accuracy |
|-----------|------|----------|-----------|--------|----|-------------|
| category | single | 100.0% | 100.0% | 100.0% | 100.0% | 92.7% |
| silhouette | single | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| fabric | single | 100.0% | 100.0% | 100.0% | 100.0% | 96.4% |
| neckline | single | 100.0% | 100.0% | 100.0% | 100.0% | 94.5% |
| sleeve | single | 100.0% | 100.0% | 100.0% | 100.0% | 98.2% |
| length | single | 100.0% | 100.0% | 100.0% | 100.0% | 98.2% |
| embellishment | multi | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| color | multi | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

*Accuracy* for single-value attributes counts a correct `null` as correct (rewarding the model for not inventing absent attributes). For multi-value attributes it is exact-set match; precision/recall/F1 are value-level.

## System comparison (held-out split)

| System | Overall F1 | Exact-record |
|--------|-----------|--------------|
| Naive baseline (gazetteer only) | 98.4% | 88.2% |
| Trained model only (single attrs, no lexicon) | 65.3% | 5.9% |
| **Hybrid (model + masking-aware gazetteer)** | **100.0%** | **100.0%** |

On this small, in-domain dataset the attribute words appear almost verbatim, so a dictionary is already a strong baseline. The classifiers trained on ~38 rows are high-precision but low-recall (they abstain when unsure), so alone they trail the lexicon. The hybrid does best: it combines both and adds embellishment-masking so trims like `sequin detail` and `lace-up` are not mistaken for the fabric. The model's standalone accuracy would rise with more training data (see the augmentation note in the README).

## Common failure cases

Pooled across all 5 CV folds (11 attribute-level errors over 55 rows):

| Failure type | Count |
|--------------|-------|
| missed (predicted null) | 7 |
| spurious (invented value) | 3 |
| confused (wrong value) | 1 |

**What drives them:**

1. **Out-of-vocabulary values.** With ~44 training rows per fold, values that appear only once or twice can be entirely in the validation fold, so the classifier never saw them and the gazetteer must carry them. More data is the direct fix.
2. **Taxonomy ambiguity.** `sequin` / `glitter` legitimately act as either fabric or embellishment, and `ball gown` is both a category word and a silhouette. These are inherently hard; resolution rules are fixed in `docs/TAXONOMY.md`.
3. **Implied vs. stated attributes.** A mermaid gown is usually floor-length, but if the text is silent the system abstains. That is correct behavior, though a strict metric still records it as a recall miss.
4. **Sparse attributes.** `length` is stated in only ~24% of rows, giving its classifier few positive examples to learn from.

### Representative errors

- #12 `category`: expected **wedding dress**, got **null** (_Long sleeve lace mermaid bridal gown with an illusion back and chapel train_)
- #12 `neckline`: expected **null**, got **illusion** (_Long sleeve lace mermaid bridal gown with an illusion back and chapel train_)
- #26 `fabric`: expected **glitter**, got **null** (_Glittery rose gold prom gown with a corset bodice and lace-up back_)
- #24 `category`: expected **wedding dress**, got **null** (_Lace trumpet wedding gown with three quarter sleeves and a scalloped V neckline_)
- #30 `sleeve`: expected **long sleeves**, got **null** (_Navy blue lace sheath dress with long illusion sleeves and a high neckline_)
- #36 `neckline`: expected **null**, got **illusion** (_Ivory lace mermaid wedding dress with illusion long sleeves and a scalloped hem_)
- #41 `category`: expected **prom gown**, got **null** (_Mauve tulle a-line prom dress with off shoulder sleeves and floral applique_)
- #23 `neckline`: expected **null**, got **cowl** (_Flowy chiffon a-line bridesmaid dress with a cowl back and spaghetti straps in dusty rose_)
- #39 `fabric`: expected **tulle**, got **null** (_Strapless a-line quinceanera gown with a beaded bodice and layered tulle skirt_)
- #43 `category`: expected **wedding dress**, got **null** (_White crepe sheath bridal gown with a square neckline, cap sleeves and a bow back_)

---

Regenerate with `python -m attrex.evaluate`.
