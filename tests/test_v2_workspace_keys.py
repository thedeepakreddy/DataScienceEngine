"""Workspace keys (for notebook kernels): they open one workspace only, expire, and can't do admin actions."""
import io

import pandas as pd
import pytest

from engine.tenancy import mint_workspace_token, verify_workspace_token

KEY = "k" * 40


@pytest.fixture()
def keyed(monkeypatch):
    monkeypatch.setenv("ENGINE_WORKSPACE_KEY", KEY)
    monkeypatch.setenv("ENGINE_TOKEN", "master-token")
    yield


def wk(tenant, ttl=600):
    return {"X-Workspace-Token": mint_workspace_token(KEY, tenant, ttl)}


def master(tenant):
    return {"X-Engine-Token": "master-token", "X-Engine-Tenant": tenant}


def test_keys_verify_and_expire():
    t = mint_workspace_token(KEY, "org-a", 60)
    assert verify_workspace_token(KEY, t) == "org-a"
    assert verify_workspace_token("x" * 40, t) is None
    assert verify_workspace_token(KEY, mint_workspace_token(KEY, "org-a", -1)) is None
    body, mac = t.split(".")
    assert verify_workspace_token(KEY, body + "." + mac[:-2] + "AA") is None
    assert verify_workspace_token(None, t) is None


def test_a_key_opens_only_its_workspace(client, keyed):
    ds = client.post("/v2/datasets", headers=master("org-key-a"), json={"name": "s", "rows": [{"x": 1}, {"x": 2}]}).json()["id"]
    client.post("/v2/catalog/datasets/sales/versions", headers=master("org-key-a"), json={"dataset_id": ds, "base": None, "label": "in"})
    # The kernel's key works without the master token, in its own workspace.
    r = client.get("/v2/catalog", headers=wk("org-key-a"))
    assert r.status_code == 200 and [d["name"] for d in r.json()["datasets"]] == ["sales"]
    # It can't be pointed at another workspace by also naming one.
    r = client.get("/v2/catalog", headers={**wk("org-key-a"), "X-Engine-Tenant": "org-key-b"})
    assert r.status_code == 401
    # Another workspace's key sees nothing of this one.
    assert client.get("/v2/catalog", headers=wk("org-key-b")).json()["datasets"] == []
    # Expired or forged keys are refused, and nothing works without a key or the master token.
    assert client.get("/v2/catalog", headers=wk("org-key-a", ttl=-5)).status_code == 401
    assert client.get("/v2/catalog", headers={"X-Workspace-Token": "nope.nope"}).status_code == 401
    assert client.get("/v2/catalog", headers={"X-Engine-Tenant": "org-key-a"}).status_code == 401


def test_a_key_cannot_do_admin_actions(client, keyed):
    assert client.delete("/v2/tenant", headers=wk("org-key-c")).status_code == 403
    assert client.post("/v2/schedules/tick", headers=wk("org-key-c")).status_code == 403
    assert client.post("/train", headers=wk("org-key-c"), json={}).status_code == 403   # only /v2


def test_download_a_table_as_parquet_and_csv(client, keyed):
    h = master("org-key-d")
    rows = [{"a": i, "b": f"x{i}"} for i in range(5)]
    ds = client.post("/v2/datasets", headers=h, json={"name": "t", "rows": rows}).json()["id"]
    client.post("/v2/catalog/datasets/items/versions", headers=h, json={"dataset_id": ds, "base": None, "label": "in"})
    r = client.get("/v2/catalog/datasets/items/data", headers=wk("org-key-d"))
    assert r.status_code == 200 and r.headers["x-catalog-version"] == "1"
    assert pd.read_parquet(io.BytesIO(r.content)).to_dict("records") == rows
    r = client.get("/v2/catalog/datasets/items/data?format=csv", headers=wk("org-key-d"))
    assert r.text.splitlines()[0] == "a,b" and len(r.text.splitlines()) == 6
    assert client.get("/v2/catalog/datasets/items/data", headers=wk("org-key-e")).status_code == 404


def test_runs_from_a_notebook_are_marked_as_the_notebooks(client, keyed):
    ds = client.post("/v2/datasets", headers=master("org-runs"), json={"name": "r", "rows": [{"x": float(i)} for i in range(30)]}).json()["id"]
    after = client.get("/v2/catalog/changes", headers=master("org-runs")).json()["seq"]
    r = client.post("/v2/run/stats.normality", headers={**wk("org-runs"), "X-Engine-User": "notebook:k_1"},
                    json={"dataset_id": ds, "params": {"column": "x"}, "mode": "sync", "tags": ["notebook:nb_1", "cell:c4"]})
    assert r.status_code == 200, r.text
    run = client.get(f"/v2/runs/{r.json()['runId']}", headers=master("org-runs")).json()
    assert run["source"] == "notebook" and run["actor"] == "notebook:k_1"
    ev = [e for e in client.get(f"/v2/catalog/changes?after={after}", headers=master("org-runs")).json()["events"] if e["kind"] == "run.finished"]
    assert ev[-1]["source"] == "notebook" and ev[-1]["tags"] == ["notebook:nb_1", "cell:c4"]
    # The same analysis from the studio (the engine token) stays an API run.
    r2 = client.post("/v2/run/stats.normality", headers=master("org-runs"), json={"dataset_id": ds, "params": {"column": "x"}, "mode": "sync", "use_cache": False})
    assert client.get(f"/v2/runs/{r2.json()['runId']}", headers=master("org-runs")).json()["source"] == "api"
