"""Run with: pytest -q   (the API test needs the trained baseline models)"""
import pytest

from nerre import CKPT_DIR, data
from nerre.metrics import ner_scores

DOC = {"pmid": "1", "text": "Lithium toxicity. Tremor followed lithium use.",
       "entities": [{"start": 0, "end": 7, "text": "Lithium", "type": "Chemical", "id": "D008094"},
                    {"start": 18, "end": 24, "text": "Tremor", "type": "Disease", "id": "D014202"}],
       "relations": {("D008094", "D014202")}}


def test_sentence_split_and_bio():
    sentences = data.to_bio([DOC])
    assert len(sentences) == 2
    assert sentences[0][1][0] == "B-Chemical"
    assert sentences[1][1][0] == "B-Disease"


def test_relation_candidates():
    pairs = list(data.relation_candidates(DOC))
    assert len(pairs) == 1 and pairs[0][4] == 1


def test_perfect_prediction_scores_one():
    tags = [["B-Disease", "I-Disease", "O"]]
    assert ner_scores(tags, tags)["Overall"]["f1"] == 1.0


def test_augment_keeps_words_and_tags_aligned():
    for words, tags in data.augment(data.to_bio([DOC]), ratio=1.0):
        assert len(words) == len(tags)


@pytest.mark.skipif(not (CKPT_DIR / "linker.pkl").exists(), reason="models not trained yet")
def test_api():
    from fastapi.testclient import TestClient

    from nerre.api import app

    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    out = client.post("/predict", json={"text": "Cisplatin caused severe nephrotoxicity."}).json()
    assert {e["type"] for e in out["entities"]} == {"Chemical", "Disease"}
    assert client.post("/predict", json={"text": ""}).status_code == 422
    assert "nerre_requests" in client.get("/metrics").text
