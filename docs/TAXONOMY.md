# Taxonomy & Labeling Guide

This document defines how product descriptions are labeled in `data/gold/labeled_dataset.jsonl`.
It exists so labels are **consistent** - the single most important property of a dataset used to
train and evaluate an extraction model.

## Attributes

| Attribute       | Type         | Absent value | Notes |
|-----------------|--------------|--------------|-------|
| `category`      | single       | `null`       | Event/garment type (bridesmaid dress, prom gown, …) |
| `silhouette`    | single       | `null`       | Body shape (a-line, mermaid, ball gown, …) |
| `fabric`        | single       | `null`       | Primary material |
| `neckline`      | single       | `null`       | Neck/strap shape |
| `sleeve`        | single       | `null`       | Sleeve/strap style |
| `length`        | single       | `null`       | Hemline length |
| `embellishment` | multi (list) | `[]`         | Decoration & construction details |
| `color`         | multi (list) | `[]`         | Open vocabulary |

The controlled vocabulary for each attribute lives in `data/schema.json`.

## Core rule: label only what is stated

Never infer. A mermaid dress usually reaches the floor, but if the text does not say a length,
`length` is `null`. This keeps the gold labels defensible and prevents the model from learning
to hallucinate.

## Disambiguation rules

These resolve the genuine overlaps in fashion vocabulary. They are applied uniformly.

1. **`ball gown` → silhouette, not category.** When "ball gown" appears it describes the shape.
   `category` is only set when a distinct event/type word is present (e.g. "prom", "wedding").

2. **`fitted` → silhouette.** "Fitted" / "form-fitting" is recorded as `silhouette: "fitted"`.

3. **Sequin & glitter are material *or* trim.**
   - The garment's main material ("sequin gown", "glitter dress") → `fabric`.
   - A localized trim ("sequin detail", "glitter waist") → `embellishment`.

4. **Strapless / off-shoulder / one-shoulder / halter → `neckline`.** These are neckline values.
   The `sleeve` field stays `null`, except **strapless → `sleeve: "sleeveless"`** (it explicitly
   states no straps).

5. **Two neckline terms** (e.g. "strapless sweetheart"): the *shape* wins the `neckline` slot
   (`sweetheart`); the strap style is handled by rule 4.

6. **Trains → `embellishment`.** "sweep train" / "chapel train" are construction details, not
   `length`.

7. **Waist descriptors → silhouette when structural.** "empire waist" → `silhouette: "empire"`.
   "ruched waist" / "beaded waist" are `embellishment`.

8. **Season/occasion adjectives are not attributes.** "winter", "summer", "bridal" (as a mood)
   carry no label. ("bridal gown" / "wedding dress" → `category: "wedding dress"`.)

## Record format (JSONL, one object per line)

```json
{
  "id": 1,
  "text": "Floor length chiffon bridesmaid dress with pleated bodice and V neckline available in sage and dusty blue",
  "attributes": {
    "category": "bridesmaid dress",
    "silhouette": null,
    "fabric": "chiffon",
    "neckline": "v-neck",
    "sleeve": null,
    "length": "floor length",
    "embellishment": ["pleated bodice"],
    "color": ["sage", "dusty blue"]
  }
}
```

## Dataset composition

- **55 examples** total (requirement: ≥ 50).
- IDs **1-10** are the exact sample descriptions from the assignment brief, labeled here.
- IDs **11-55** are additional descriptions written to cover every attribute value at least
  once and to include the known hard cases (ambiguous fabric/embellishment, multi-value color,
  absent attributes).
- Suggested split: **stratified 70/30** → ~38 train / ~17 held-out gold test. The test set is
  hand-verified and kept free of any synthetic augmentation.
