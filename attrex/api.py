"""FastAPI service exposing POST /extract.

Run:
    python -m uvicorn attrex.api:app --reload
Then open http://127.0.0.1:8000/docs for the interactive documentation.
"""

from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .pipeline import Extractor

app = FastAPI(
    title="Product Attribute Extraction API",
    description="Convert unstructured apparel descriptions into structured attributes.",
    version=__version__,
)

# Lazily loaded so the module imports even before a model is trained.
_extractor: Optional[Extractor] = None


def get_extractor() -> Extractor:
    global _extractor
    if _extractor is None:
        _extractor = Extractor.load()
    return _extractor


class ExtractRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Free-text product description.")
    model_config = {
        "json_schema_extra": {
            "example": {
                "text": "Floor length chiffon bridesmaid dress with pleated bodice "
                        "and V neckline in sage and dusty blue"
            }
        }
    }


class Attributes(BaseModel):
    category: Optional[str] = None
    silhouette: Optional[str] = None
    fabric: Optional[str] = None
    neckline: Optional[str] = None
    sleeve: Optional[str] = None
    length: Optional[str] = None
    embellishment: List[str] = []
    color: List[str] = []


class ExtractResponse(BaseModel):
    text: str
    attributes: Attributes
    confidence: Dict[str, float]
    model_version: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/extract", response_model=ExtractResponse)
def extract(request: ExtractRequest) -> ExtractResponse:
    try:
        extractor = get_extractor()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    attrs, confidence = extractor.extract(request.text)
    return ExtractResponse(
        text=request.text,
        attributes=Attributes(**attrs),
        confidence=confidence,
        model_version=__version__,
    )
