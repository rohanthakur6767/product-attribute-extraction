"""Run the extractor over the assignment's sample descriptions.

Handy for the demo recording:
    python scripts/demo.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from attrex.pipeline import Extractor  # noqa: E402

SAMPLES = [
    "Floor length chiffon bridesmaid dress with pleated bodice and V neckline available in sage and dusty blue",
    "Sparkly sequin fitted prom gown featuring a deep illusion neckline and open back",
    "Off shoulder satin ball gown with corset bodice and sweep train in royal navy",
    "Lace mermaid wedding dress with long sleeves and scalloped hem",
    "Short cocktail dress with feather trim and beaded waist detail",
    "Tulle A line evening gown with floral embroidery and cap sleeves",
    "Stretch jersey sheath dress with ruched waist and side slit",
    "Strapless sweetheart neckline glitter gown with layered skirt",
    "One shoulder draped chiffon dress with high slit and empire waist",
    "Velvet winter formal dress with square neckline and puff sleeves",
]


def main() -> None:
    extractor = Extractor.load()
    for i, text in enumerate(SAMPLES, 1):
        attrs, conf = extractor.extract(text)
        print(f"\n[{i}] {text}")
        print(json.dumps({"attributes": attrs}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
