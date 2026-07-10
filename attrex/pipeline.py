"""End-to-end extraction pipeline combining the ML model and the gazetteer."""

import re
from typing import Dict, Optional, Tuple

import joblib

from .gazetteer import Gazetteer
from .normalize import clean
from .schema import MODELS_DIR, MULTI_ATTRS, NONE_LABEL, SINGLE_ATTRS

MODEL_FILE = MODELS_DIR / "attr_models.joblib"
_STRAPLESS = re.compile(r"\bstrapless\b")


class Extractor:
    """Hybrid extractor: gazetteer proposes a value per single attribute (fabric
    on embellishment-masked text); the classifier fills gaps where it is silent.
    color and embellishment are always gazetteer-extracted. Pass
    use_gazetteer_for_single=False for the model-only variant used in evaluation.
    """

    def __init__(self, models: dict, use_gazetteer_for_single: bool = True) -> None:
        self.models = models
        self.gaz = Gazetteer()
        self.use_gaz = use_gazetteer_for_single

    @classmethod
    def load(cls, **kwargs) -> "Extractor":
        if not MODEL_FILE.exists():
            raise FileNotFoundError(
                f"No trained model at {MODEL_FILE}. Run `python -m attrex.train` first."
            )
        return cls(joblib.load(MODEL_FILE), **kwargs)

    def extract(self, text: str) -> Tuple[Dict[str, object], Dict[str, float]]:
        cleaned = clean(text)
        masked = self.gaz.mask_embellishment(cleaned)
        attrs: Dict[str, object] = {}
        conf: Dict[str, float] = {}

        for attr in SINGLE_ATTRS:
            attrs[attr], conf[attr] = self._resolve_single(attr, cleaned, masked)

        # Domain rule: "strapless" explicitly means no sleeves.
        if self.use_gaz and attrs["sleeve"] is None and _STRAPLESS.search(cleaned):
            attrs["sleeve"], conf["sleeve"] = "sleeveless", max(conf["sleeve"], 0.7)

        attrs["embellishment"] = self.gaz.match_embellishment(cleaned)
        attrs["color"] = self.gaz.match_color(cleaned)
        conf["embellishment"] = 1.0 if attrs["embellishment"] else 0.0
        conf["color"] = 1.0 if attrs["color"] else 0.0
        return attrs, conf

    def _resolve_single(
        self, attr: str, cleaned: str, masked: str
    ) -> Tuple[Optional[str], float]:
        model = self.models[attr]
        classes = list(model.classes_)
        proba = model.predict_proba([cleaned])[0]
        top = int(proba.argmax())
        ml_pred, ml_conf = classes[top], float(proba[top])
        none_conf = float(proba[classes.index(NONE_LABEL)]) if NONE_LABEL in classes else 0.0

        if self.use_gaz:
            gaz_text = masked if attr == "fabric" else cleaned
            gaz_val = self.gaz.match_single(attr, gaz_text)
            if gaz_val is not None:
                return gaz_val, round(0.95 if ml_pred == gaz_val else 0.8, 3)
            if attr == "fabric":
                # Fabric vocab is fully covered post-masking, so no match means
                # no material stated; don't let the model invent one.
                return None, round(none_conf, 3)

        if ml_pred != NONE_LABEL:
            return ml_pred, round(ml_conf, 3)
        return None, round(none_conf, 3)


class RuleBasedExtractor:
    """Naive gazetteer-only baseline (no masking, no model) for comparison."""

    def __init__(self) -> None:
        self.gaz = Gazetteer()

    def extract(self, text: str) -> Tuple[Dict[str, object], Dict[str, float]]:
        cleaned = clean(text)
        attrs: Dict[str, object] = {a: self.gaz.match_single(a, cleaned) for a in SINGLE_ATTRS}
        if attrs["neckline"] == "strapless" and attrs["sleeve"] is None:
            attrs["sleeve"] = "sleeveless"
        attrs["embellishment"] = self.gaz.match_embellishment(cleaned)
        attrs["color"] = self.gaz.match_color(cleaned)
        conf = {a: (1.0 if attrs[a] else 0.0) for a in SINGLE_ATTRS + MULTI_ATTRS}
        return attrs, conf
