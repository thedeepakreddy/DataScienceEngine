"""Workspaces (X-Engine-Tenant) are fully separate: nothing one tenant stores is visible to another."""
import time

import pytest

A = {"X-Engine-Tenant": "org-alpha"}
B = {"X-Engine-Tenant": "org-bravo"}
ROWS = [{"x": i, "y": 2 * i + (i % 3), "g": "a" if i % 2 else "b"} for i in range(60)]


def upload(client, headers, name="t"):
    r = client.post("/v2/datasets", json={"name": name, "rows": ROWS}, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def test_datasets_are_private_to_their_tenant(client):
    ds = upload(client, A, "alpha-sales")
    assert ds in {d["id"] for d in client.get("/v2/datasets", headers=A).json()}
    assert ds not in {d["id"] for d in client.get("/v2/datasets", headers=B).json()}
    assert ds not in {d["id"] for d in client.get("/v2/datasets").json()}  # nor in the shared legacy space
    assert client.get(f"/v2/datasets/{ds}", headers=B).status_code == 404
    assert client.get(f"/v2/datasets/{ds}/preview", headers=B).status_code == 404
    assert client.post(f"/v2/datasets/{ds}/query", json={"sql": "select count(*) from data"}, headers=B).status_code == 404
    r = client.post("/v2/run/stats.compare", json={"dataset_id": ds, "params": {"a": "x", "b": "g"}}, headers=B)
    assert r.status_code == 404
    assert client.delete(f"/v2/datasets/{ds}", headers=B).status_code == 404
    assert client.get(f"/v2/datasets/{ds}", headers=A).status_code == 200


def test_runs_jobs_and_models_stay_with_the_tenant_that_started_them(client):
    ds = upload(client, A)
    r = client.post("/v2/run/ml.automl", headers=A, json={"dataset_id": ds, "mode": "job", "params": {
        "target": "y", "time_budget_s": 5, "max_trials_per_model": 1, "models": ["linear"], "name": "alpha-model"}})
    assert r.status_code == 200, r.text
    job, run_id = r.json()["job"]["id"], r.json()["runId"]
    # The job runs in a worker thread: it must still write to tenant A.
    deadline = time.time() + 120
    while time.time() < deadline and client.get(f"/v2/jobs/{job}", headers=A).json()["status"] not in ("done", "failed"):
        time.sleep(0.5)
    assert client.get(f"/v2/jobs/{job}", headers=A).json()["status"] == "done"
    assert client.get(f"/v2/jobs/{job}", headers=B).status_code == 404
    assert client.get(f"/v2/jobs/{job}/result", headers=B).status_code == 404
    assert client.get(f"/v2/runs/{run_id}", headers=B).status_code == 404
    assert run_id in {x["id"] for x in client.get("/v2/runs", headers=A).json()}
    assert run_id not in {x["id"] for x in client.get("/v2/runs", headers=B).json()}
    names_a = {m.get("name") for m in client.get("/v2/models", headers=A).json()}
    assert "alpha-model" in names_a
    assert "alpha-model" not in {m.get("name") for m in client.get("/v2/models", headers=B).json()}
    assert client.post("/v2/models/alpha-model/predict", json={"rows": [{"x": 1, "g": "a"}]}, headers=B).status_code == 404
    assert client.post("/v2/models/alpha-model/predict", json={"rows": [{"x": 1, "g": "a"}]}, headers=A).status_code == 200


def test_audit_log_is_per_tenant(client):
    client.get("/v2/datasets", headers={"X-Engine-Tenant": "org-audit1", "X-Engine-User": "ana@alpha.example"})
    log_1 = client.get("/v2/audit", headers={"X-Engine-Tenant": "org-audit1"}).json()
    log_2 = client.get("/v2/audit", headers={"X-Engine-Tenant": "org-audit2"}).json()
    assert any(e.get("actor") == "ana@alpha.example" for e in log_1)
    assert not any(e.get("actor") == "ana@alpha.example" for e in log_2)


def test_bad_tenant_names_are_refused(client):
    for bad in ["../x", "a", "white space", "x" * 80]:
        r = client.get("/v2/datasets", headers={"X-Engine-Tenant": bad})
        assert r.status_code == 400 and r.json()["code"] == "bad_tenant", bad


def test_require_tenant_mode(client, monkeypatch):
    monkeypatch.setenv("ENGINE_REQUIRE_TENANT", "1")
    r = client.get("/v2/datasets")
    assert r.status_code == 400 and r.json()["code"] == "tenant_required"
    assert client.get("/v2/info").status_code == 200  # describes the engine, not anyone's data
    assert client.get("/v2/capabilities").status_code == 200
    assert client.get("/v2/datasets", headers=A).status_code == 200
    assert client.get("/health").status_code == 200


def test_workspace_usage_and_erase(client):
    t = {"X-Engine-Tenant": "anon-erase-me"}
    ds = upload(client, t)
    info = client.get("/v2/tenant", headers=t).json()
    assert info["tenant"] == "anon-erase-me" and info["datasets"] == 1 and info["bytesUsed"] > 0
    assert info["anonymousRetentionDays"] is not None
    r = client.delete("/v2/tenant", headers=t)
    assert r.status_code == 200 and r.json()["files"] >= 2
    assert client.get(f"/v2/datasets/{ds}", headers=t).status_code == 404
    assert client.get("/v2/tenant", headers=t).json()["datasets"] == 0
    # The shared legacy space can't be erased by accident.
    assert client.delete("/v2/tenant").status_code == 400


def test_storage_quota(client, monkeypatch):
    monkeypatch.setenv("ENGINE_TENANT_MAX_MB", "0.001")  # about 1 KB
    from engine import api

    api.engine._tenants.pop("org-tiny", None)  # quota is read when the workspace is opened
    r = client.post("/v2/datasets", json={"name": "big", "rows": ROWS * 20}, headers={"X-Engine-Tenant": "org-tiny"})
    assert r.status_code == 413 and r.json()["code"] == "quota_exceeded"
    api.engine._tenants.pop("org-tiny", None)


def test_schedules_run_as_their_own_tenant(client):
    t = {"X-Engine-Tenant": "org-sched"}
    ds = upload(client, t)
    r = client.post("/v2/schedules", headers=t, json={"every_minutes": 5, "start_at": time.time() - 1,
                                                     "steps": [{"capability": "data.profile", "dataset_id": ds}]})
    assert r.status_code == 200, r.text
    started = client.post("/v2/schedules/tick?wait=true").json()["started"]  # the scheduler: no tenant
    mine = [s for s in started if s.get("tenant") == "org-sched"]
    assert mine and mine[0]["status"] == "done"
    assert client.get(f"/v2/jobs/{mine[0]['job']}", headers=t).status_code == 200
    assert client.get(f"/v2/jobs/{mine[0]['job']}", headers=B).status_code == 404


def test_idle_anonymous_workspaces_are_purged(client):
    from engine import api

    t = {"X-Engine-Tenant": "anon-old-visitor"}
    ds = upload(client, t)
    keep = {"X-Engine-Tenant": "org-keeps-data"}
    ds_keep = upload(client, keep)
    gone = api.engine.purge_inactive(now=time.time() + 400 * 86400)
    assert "anon-old-visitor" in gone and "org-keeps-data" not in gone
    assert client.get(f"/v2/datasets/{ds}", headers=t).status_code == 404
    assert client.get(f"/v2/datasets/{ds_keep}", headers=keep).status_code == 200


def test_gcs_import_cannot_reach_other_workspaces():
    from engine.capabilities.data_connectors import check_gcs_access
    from engine.core import EngineError
    from engine.tenancy import PrefixedStorage, tenant_scope

    class Bucket:
        name = "engine-bucket"

    class FakeGcs:
        kind = "gcs"
        bucket = Bucket()

        def _k(self, key):
            return f"engine/{key}"

        def list(self, prefix):
            return []

    from engine import api

    saved = api.engine
    try:
        api.engine = api.Engine.__new__(api.Engine)
        api.engine.base = FakeGcs()
        api.engine.get = lambda tenant: type("S", (), {"storage": PrefixedStorage(FakeGcs(), f"tenants/{tenant}")})()
        with tenant_scope("org-alpha"):
            check_gcs_access("engine-bucket", "engine/tenants/org-alpha/uploads/2026/file.csv")
            check_gcs_access("customer-bucket", "anything/file.csv")  # someone else's bucket: their IAM decides
            with pytest.raises(EngineError):
                check_gcs_access("engine-bucket", "engine/tenants/org-bravo/datasets/ds_x/data.parquet")
            with pytest.raises(EngineError):
                check_gcs_access("engine-bucket", "engine/tenants/org-alpha/models/m/model.joblib")
    finally:
        api.engine = saved
