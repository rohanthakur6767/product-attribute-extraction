"""Tests for the extraction pipeline, gazetteer and API."""

import pytest

from attrex.dataset import load_records
from attrex.gazetteer import Gazetteer
from attrex.normalize import clean
from attrex.pipeline import MODEL_FILE, Extractor
from attrex.schema import ALL_ATTRS


@pytest.fixture(scope="session")
def trained_model():
    """Ensure a trained model exists (train once if missing)."""
    if not MODEL_FILE.exists():
        from attrex.train import main as train_main
        train_main()
    return Extractor.load()


def test_dataset_integrity():
    records = load_records()
    assert len(records) >= 50, "assignment requires at least 50 labeled examples"
    for r in records:
        assert set(r["attributes"]) == set(ALL_ATTRS)


def test_normalize():
    assert clean("Floor-Length V-Neck!") == "floor length v neck"


def test_gazetteer_color_multiword_wins():
    gaz = Gazetteer()
    # "dusty blue" must win over bare "blue"; both colors captured.
    colors = gaz.match_color(clean("available in sage and dusty blue"))
    assert set(colors) == {"sage", "dusty blue"}


def test_gazetteer_embellishment():
    gaz = Gazetteer()
    emb = gaz.match_embellishment(clean("with pleated bodice and open back"))
    assert "pleated bodice" in emb and "open back" in emb


def test_extractor_end_to_end(trained_model):
    attrs, conf = trained_model.extract(
        "Floor length chiffon bridesmaid dress with pleated bodice "
        "and V neckline in sage and dusty blue"
    )
    assert attrs["fabric"] == "chiffon"
    assert attrs["neckline"] == "v-neck"
    assert attrs["category"] == "bridesmaid dress"
    assert "sage" in attrs["color"] and "dusty blue" in attrs["color"]
    assert set(conf) == set(ALL_ATTRS)


def test_api_extract(trained_model):
    from fastapi.testclient import TestClient
    from attrex.api import app

    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"

    resp = client.post("/extract", json={"text": "Lace mermaid wedding dress with long sleeves"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["attributes"]["silhouette"] == "mermaid"
    assert body["attributes"]["fabric"] == "lace"
