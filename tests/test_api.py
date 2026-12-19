"""FastAPI schema & route validation tests."""

from fastapi.testclient import TestClient

from src.api.main import app


def test_openapi_routes_registered() -> None:
    client = TestClient(app)
    schema = client.get("/openapi.json").json()
    paths = set(schema["paths"].keys())
    assert "/health" in paths
    assert "/v1/ingest" in paths
    assert "/v1/search/dense" in paths
    assert "/v1/search/sparse" in paths
    assert "/v1/search/hybrid" in paths


def test_dense_search_rejects_missing_tenant() -> None:
    client = TestClient(app)
    resp = client.post("/v1/search/dense", json={"query_embedding": [0.1, 0.2], "filters": {}})
    assert resp.status_code == 422
