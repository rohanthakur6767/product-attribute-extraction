"""Evaluate the pipeline and write docs/EVALUATION.md + models/metrics.json.

Reports the held-out split (the saved model the API serves) plus 5-fold
cross-validation over all 55 rows, whose pooled errors feed the failure analysis.

Usage:
    python -m attrex.evaluate
"""

import json
from collections import Counter
from statistics import mean, pstdev
from typing import List, Set, Tuple

from sklearn.model_selection import KFold

from .dataset import SEED, load_records, split_records
from .model import train_single_attr_models
from .normalize import clean
from .pipeline import Extractor, RuleBasedExtractor
from .schema import ALL_ATTRS, DOCS_DIR, MODELS_DIR, MULTI_ATTRS, NONE_LABEL, SINGLE_ATTRS


# --------------------------------------------------------------------------- #
# Metric helpers
# --------------------------------------------------------------------------- #
def _prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def _items(attrs: dict) -> Set[Tuple[str, str]]:
    items: Set[Tuple[str, str]] = set()
    for attr in SINGLE_ATTRS:
        if attrs[attr]:
            items.add((attr, attrs[attr]))
    for attr in MULTI_ATTRS:
        for value in attrs[attr]:
            items.add((attr, value))
    return items


def compute_metrics(golds: List[dict], preds: List[dict]) -> dict:
    single = {a: dict(correct=0, tp=0, pred_pos=0, gold_pos=0) for a in SINGLE_ATTRS}
    multi = {a: dict(tp=0, fp=0, fn=0, exact=0) for a in MULTI_ATTRS}
    o_tp = o_fp = o_fn = exact_records = 0

    for gold, pred in zip(golds, preds):
        for a in SINGLE_ATTRS:
            g, p = gold[a], pred[a]
            single[a]["correct"] += int(g == p)
            single[a]["gold_pos"] += int(g is not None)
            single[a]["pred_pos"] += int(p is not None)
            single[a]["tp"] += int(g is not None and g == p)
        for a in MULTI_ATTRS:
            g, p = set(gold[a]), set(pred[a])
            multi[a]["tp"] += len(g & p)
            multi[a]["fp"] += len(p - g)
            multi[a]["fn"] += len(g - p)
            multi[a]["exact"] += int(g == p)
        gi, pi = _items(gold), _items(pred)
        o_tp += len(gi & pi)
        o_fp += len(pi - gi)
        o_fn += len(gi - pi)
        exact_records += int(all(gold[a] == pred[a] for a in SINGLE_ATTRS)
                             and all(set(gold[a]) == set(pred[a]) for a in MULTI_ATTRS))

    n = len(golds)
    per_attr = {}
    for a in SINGLE_ATTRS:
        s = single[a]
        p, r, f = _prf(s["tp"], s["pred_pos"] - s["tp"], s["gold_pos"] - s["tp"])
        per_attr[a] = dict(accuracy=s["correct"] / n, precision=p, recall=r, f1=f, kind="single")
    for a in MULTI_ATTRS:
        m = multi[a]
        p, r, f = _prf(m["tp"], m["fp"], m["fn"])
        per_attr[a] = dict(accuracy=m["exact"] / n, precision=p, recall=r, f1=f, kind="multi")

    op, orc, of = _prf(o_tp, o_fp, o_fn)
    return dict(
        n=n,
        per_attr=per_attr,
        overall=dict(precision=op, recall=orc, f1=of),
        exact_record_accuracy=exact_records / n,
        attribute_accuracy_mean=sum(per_attr[a]["accuracy"] for a in ALL_ATTRS) / len(ALL_ATTRS),
    )


def evaluate(extractor, records=None) -> dict:
    records = records if records is not None else split_records()[1]
    golds = [r["attributes"] for r in records]
    preds = [extractor.extract(r["text"])[0] for r in records]
    return compute_metrics(golds, preds)


def collect_errors(records: List[dict], preds: List[dict]) -> List[dict]:
    errors: List[dict] = []
    for r, pred in zip(records, preds):
        gold = r["attributes"]
        for a in SINGLE_ATTRS:
            g, p = gold[a], pred[a]
            if g == p:
                continue
            kind = ("missed (predicted null)" if p is None else
                    "spurious (invented value)" if g is None else
                    "confused (wrong value)")
            errors.append(dict(id=r["id"], attr=a, gold=g, pred=p, kind=kind, text=r["text"]))
        for a in MULTI_ATTRS:
            g, p = set(gold[a]), set(pred[a])
            for v in g - p:
                errors.append(dict(id=r["id"], attr=a, gold=v, pred=None,
                                   kind="missed (predicted null)", text=r["text"]))
            for v in p - g:
                errors.append(dict(id=r["id"], attr=a, gold=None, pred=v,
                                   kind="spurious (invented value)", text=r["text"]))
    return errors


# --------------------------------------------------------------------------- #
# Cross-validation
# --------------------------------------------------------------------------- #
def cross_validate(k: int = 5) -> dict:
    records = load_records()
    kf = KFold(n_splits=k, shuffle=True, random_state=SEED)
    fold_f1, fold_exact = [], []
    attr_acc = {a: [] for a in ALL_ATTRS}
    errors: List[dict] = []

    for train_idx, val_idx in kf.split(records):
        train = [records[i] for i in train_idx]
        val = [records[i] for i in val_idx]
        texts = [clean(r["text"]) for r in train]
        labels = {a: [(r["attributes"][a] or NONE_LABEL) for r in train] for a in SINGLE_ATTRS}
        extractor = Extractor(train_single_attr_models(texts, labels))

        preds = [extractor.extract(r["text"])[0] for r in val]
        m = compute_metrics([r["attributes"] for r in val], preds)
        fold_f1.append(m["overall"]["f1"])
        fold_exact.append(m["exact_record_accuracy"])
        for a in ALL_ATTRS:
            attr_acc[a].append(m["per_attr"][a]["accuracy"])
        errors.extend(collect_errors(val, preds))

    return dict(
        k=k,
        f1_mean=mean(fold_f1), f1_std=pstdev(fold_f1),
        exact_mean=mean(fold_exact),
        attr_acc_mean={a: mean(v) for a, v in attr_acc.items()},
        errors=errors,
    )


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def build_report(model_metrics, base_metrics, mlonly_metrics, cv) -> str:
    pa = model_metrics["per_attr"]
    lines = [
        "# Evaluation Report",
        "",
        f"Held-out test set: **{model_metrics['n']} descriptions** "
        "(30% of the 55-row gold dataset, fixed seed=42, no synthetic data).",
        "",
        "## Headline metrics (hybrid, held-out split)",
        "",
        f"- **Overall micro-F1:** {_pct(model_metrics['overall']['f1'])} "
        f"(precision {_pct(model_metrics['overall']['precision'])}, "
        f"recall {_pct(model_metrics['overall']['recall'])})",
        f"- **Mean attribute accuracy:** {_pct(model_metrics['attribute_accuracy_mean'])}",
        f"- **Exact-record match** (all 8 attributes correct): "
        f"{_pct(model_metrics['exact_record_accuracy'])}",
        "",
        f"## Cross-validation ({cv['k']}-fold, all 55 rows)",
        "",
        "A single 17-row split is too small to trust on its own, so we also run "
        f"{cv['k']}-fold CV, retraining every fold:",
        "",
        f"- **Overall micro-F1:** {_pct(cv['f1_mean'])} (± {_pct(cv['f1_std'])} across folds)",
        f"- **Exact-record match:** {_pct(cv['exact_mean'])}",
        "",
        "## Attribute-level results (held-out split)",
        "",
        "| Attribute | Type | Accuracy | Precision | Recall | F1 | CV accuracy |",
        "|-----------|------|----------|-----------|--------|----|-------------|",
    ]
    for a in ALL_ATTRS:
        m = pa[a]
        lines.append(f"| {a} | {m['kind']} | {_pct(m['accuracy'])} | {_pct(m['precision'])} | "
                     f"{_pct(m['recall'])} | {_pct(m['f1'])} | {_pct(cv['attr_acc_mean'][a])} |")

    lines += [
        "",
        "*Accuracy* for single-value attributes counts a correct `null` as correct "
        "(rewarding the model for not inventing absent attributes). For multi-value "
        "attributes it is exact-set match; precision/recall/F1 are value-level.",
        "",
        "## System comparison (held-out split)",
        "",
        "| System | Overall F1 | Exact-record |",
        "|--------|-----------|--------------|",
        f"| Naive baseline (gazetteer only) | {_pct(base_metrics['overall']['f1'])} | "
        f"{_pct(base_metrics['exact_record_accuracy'])} |",
        f"| Trained model only (single attrs, no lexicon) | "
        f"{_pct(mlonly_metrics['overall']['f1'])} | {_pct(mlonly_metrics['exact_record_accuracy'])} |",
        f"| **Hybrid (model + masking-aware gazetteer)** | "
        f"**{_pct(model_metrics['overall']['f1'])}** | "
        f"**{_pct(model_metrics['exact_record_accuracy'])}** |",
        "",
        "On this small, in-domain dataset the attribute words appear almost verbatim, so "
        "a dictionary is already a strong baseline. The classifiers trained on ~38 rows "
        "are high-precision but low-recall (they abstain when unsure), so alone they trail "
        "the lexicon. The hybrid does best: it combines both and adds embellishment-masking "
        "so trims like `sequin detail` and `lace-up` are not mistaken for the fabric. The "
        "model's standalone accuracy would rise with more training data (see the "
        "augmentation note in the README).",
        "",
        "## Common failure cases",
        "",
        f"Pooled across all {cv['k']} CV folds ({len(cv['errors'])} attribute-level errors "
        "over 55 rows):",
        "",
        "| Failure type | Count |",
        "|--------------|-------|",
    ]
    buckets = Counter(e["kind"] for e in cv["errors"])
    for kind, count in buckets.most_common():
        lines.append(f"| {kind} | {count} |")

    lines += [
        "",
        "**What drives them:**",
        "",
        "1. **Out-of-vocabulary values.** With ~44 training rows per fold, values that "
        "appear only once or twice can be entirely in the validation fold, so the "
        "classifier never saw them and the gazetteer must carry them. More data is the "
        "direct fix.",
        "2. **Taxonomy ambiguity.** `sequin` / `glitter` legitimately act as either fabric "
        "or embellishment, and `ball gown` is both a category word and a silhouette. These "
        "are inherently hard; resolution rules are fixed in `docs/TAXONOMY.md`.",
        "3. **Implied vs. stated attributes.** A mermaid gown is usually floor-length, but "
        "if the text is silent the system abstains. That is correct behavior, though a "
        "strict metric still records it as a recall miss.",
        "4. **Sparse attributes.** `length` is stated in only ~24% of rows, giving its "
        "classifier few positive examples to learn from.",
        "",
        "### Representative errors",
        "",
    ]
    for e in cv["errors"][:10]:
        g = e["gold"] if e["gold"] is not None else "null"
        p = e["pred"] if e["pred"] is not None else "null"
        lines.append(f"- #{e['id']} `{e['attr']}`: expected **{g}**, got **{p}** "
                     f"(_{e['text']}_)")

    lines += ["", "---", "", "Regenerate with `python -m attrex.evaluate`.", ""]
    return "\n".join(lines)


def main() -> None:
    model = Extractor.load()
    mlonly = Extractor.load(use_gazetteer_for_single=False)
    baseline = RuleBasedExtractor()

    model_metrics = evaluate(model)
    mlonly_metrics = evaluate(mlonly)
    base_metrics = evaluate(baseline)
    cv = cross_validate(k=5)

    print(f"Held-out test records: {model_metrics['n']}")
    print(f"Hybrid overall F1:     {_pct(model_metrics['overall']['f1'])}")
    print(f"Hybrid exact-record:   {_pct(model_metrics['exact_record_accuracy'])}")
    print(f"5-fold CV F1:          {_pct(cv['f1_mean'])} (+/- {_pct(cv['f1_std'])})")
    print(f"Model-only F1:         {_pct(mlonly_metrics['overall']['f1'])}")
    print(f"Naive baseline F1:     {_pct(base_metrics['overall']['f1'])}\n")
    print(f"{'attribute':13}{'acc':>8}{'prec':>8}{'rec':>8}{'f1':>8}{'cv_acc':>9}")
    for a in ALL_ATTRS:
        m = model_metrics["per_attr"][a]
        print(f"{a:13}{_pct(m['accuracy']):>8}{_pct(m['precision']):>8}"
              f"{_pct(m['recall']):>8}{_pct(m['f1']):>8}{_pct(cv['attr_acc_mean'][a]):>9}")

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "EVALUATION.md").write_text(
        build_report(model_metrics, base_metrics, mlonly_metrics, cv), encoding="utf-8")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "metrics.json").write_text(json.dumps({
        "hybrid": model_metrics, "model_only": mlonly_metrics,
        "baseline": base_metrics,
        "cross_validation": {k: v for k, v in cv.items() if k != "errors"},
    }, indent=2), encoding="utf-8")
    print(f"\nWrote {DOCS_DIR / 'EVALUATION.md'} and {MODELS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
