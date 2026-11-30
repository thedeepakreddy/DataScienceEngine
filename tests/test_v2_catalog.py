"""The workspace catalog: named datasets with versions, an activity log, conflict checks and live changes."""
import threading
import time

T = {"X-Engine-Tenant": "org-catalog"}
OTHER = {"X-Engine-Tenant": "org-catalog-other"}


def ds(client, rows, headers=T):
    r = client.post("/v2/datasets", json={"name": "t", "rows": rows}, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def add(client, name, dataset_id, base, headers=T, **extra):
    return client.post(f"/v2/catalog/datasets/{name}/versions", headers=headers,
                       json={"dataset_id": dataset_id, "base": base, "label": extra.pop("label", "change"), **extra})


def test_versions_head_and_record(client):
    a = ds(client, [{"x": 1}, {"x": 2}])
    b = ds(client, [{"x": 1}, {"x": 2}, {"x": 3}])
    r = add(client, "sales", a, None, label="Imported", surface="studio", origin="tab-1")
    assert r.status_code == 200, r.text
    assert r.json()["version"] == 1
    r = add(client, "sales", b, 1, label="Added a row", surface="notebook", code="df = df.append(row)",
            operation={"op": "append"})
    assert r.json()["version"] == 2 and r.json()["parent"] == 1
    cat = client.get("/v2/catalog", headers=T).json()
    sales = next(d for d in cat["datasets"] if d["name"] == "sales")
    assert sales["head"] == 2 and [v["version"] for v in sales["versions"]] == [1, 2]
    assert sales["current"]["datasetId"] == b and sales["current"]["rows"] == 3
    full = client.get("/v2/catalog/datasets/sales?version=2", headers=T).json()
    assert full["code"] == "df = df.append(row)" and full["surface"] == "notebook"


def test_stale_writes_are_refused_unless_forced(client):
    a = ds(client, [{"y": 1}])
    b = ds(client, [{"y": 2}])
    c = ds(client, [{"y": 3}])
    add(client, "orders", a, None)
    add(client, "orders", b, 1)                       # someone else moved it to v2
    r = add(client, "orders", c, 1)                   # still based on v1
    assert r.status_code == 409 and r.json()["code"] == "version_conflict"
    r = add(client, "orders", c, 1, force=True)       # explicit replace: allowed, and marked
    assert r.status_code == 200 and r.json()["version"] == 3 and r.json()["forced"] is True
    # A new name must say it's new (base null) - claiming a base for a missing name is fine only as a new name.
    assert add(client, "orders", c, None).status_code == 409


def test_head_moves_are_undo(client):
    a = ds(client, [{"z": 1}])
    b = ds(client, [{"z": 2}])
    add(client, "events", a, None)
    add(client, "events", b, 1)
    r = client.post("/v2/catalog/datasets/events/head", headers=T, json={"version": 1, "base": 2, "reason": "Undo"})
    assert r.status_code == 200 and r.json()["head"] == 1
    assert client.post("/v2/catalog/datasets/events/head", headers=T, json={"version": 2, "base": 2}).status_code == 409
    assert client.post("/v2/catalog/datasets/events/head", headers=T, json={"version": 9, "base": 1}).status_code == 404


def test_activity_log_and_live_wait(client):
    start = client.get("/v2/catalog/changes", headers=T).json()["seq"]
    a = ds(client, [{"w": 1}])

    def later():
        time.sleep(0.4)
        add(client, "live", a, None, surface="agent", origin="tab-9")

    threading.Thread(target=later).start()
    t0 = time.monotonic()
    r = client.get(f"/v2/catalog/changes?after={start}&wait=10", headers=T).json()
    assert time.monotonic() - t0 < 5, "a write on the same instance wakes the waiting reader at once"
    ev = r["events"][-1]
    assert ev["kind"] == "dataset.version" and ev["name"] == "live" and ev["surface"] == "agent" and ev["origin"] == "tab-9"
    assert r["seq"] > start
    # Nothing new: returns empty when not waiting.
    assert client.get(f"/v2/catalog/changes?after={r['seq']}", headers=T).json()["events"] == []


def test_finished_analyses_appear_in_the_activity(client):
    rows = [{"a": i, "b": 2 * i + (i % 3)} for i in range(40)]
    d = ds(client, rows)
    seq = client.get("/v2/catalog/changes", headers=T).json()["seq"]
    r = client.post("/v2/run/stats.compare", headers=T, json={"dataset_id": d, "params": {"a": "a", "b": "b"}, "mode": "sync"})
    assert r.status_code == 200, r.text
    events = client.get(f"/v2/catalog/changes?after={seq}", headers=T).json()["events"]
    assert any(e["kind"] == "run.finished" and e["capability"] == "stats.compare" and e["runId"] == r.json()["runId"] for e in events)


def test_catalog_is_per_workspace(client):
    a = ds(client, [{"q": 1}])
    add(client, "private_table", a, None)
    assert all(d["name"] != "private_table" for d in client.get("/v2/catalog", headers=OTHER).json()["datasets"])
    assert client.get("/v2/catalog/datasets/private_table", headers=OTHER).status_code == 404
    # Another workspace can't attach this workspace's data to its own catalog.
    assert add(client, "stolen", a, None, headers=OTHER).status_code == 404


def test_names_must_work_in_sql_python_and_r(client):
    a = ds(client, [{"n": 1}])
    for bad in ["1sales", "sales-2026", "drop table", "x" * 70]:
        assert add(client, bad, a, None).status_code in (404, 422), bad


def test_concurrent_writers_never_lose_a_version(client):
    from engine import api

    cat = api.engine.get("org-catalog-race").catalog
    data = [ds(client, [{"r": i}], headers={"X-Engine-Tenant": "org-catalog-race"}) for i in range(4)]
    errors = []

    def writer(i):
        try:
            cat.add_version("race", data[i % 4], None, label=f"w{i}", force=True)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(16)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    d = cat.dataset("race")
    assert [v["version"] for v in d["versions"]] == list(range(1, 17)) and d["head"] == 16


def test_catalog_rereads_only_when_storage_changed(tmp_path):
    """With storage that reports a generation (Cloud Storage), checks for news don't re-read the record."""
    from engine.catalog import Catalog
    from engine.storage import LocalStorage

    class Counting(LocalStorage):
        reads = 0
        gen = 0

        def get_versioned(self, key):
            Counting.reads += 1
            return super().get_versioned(key)

        def put_if(self, key, data, token):
            ok = super().put_if(key, data, token)
            Counting.gen += ok
            return ok

        def stamp(self, key):
            return str(Counting.gen) if self.exists(key) else None

    cat = Catalog(Counting(str(tmp_path)))
    cat.add_version("t", "ds_1", None, label="first")
    Counting.reads = 0
    for _ in range(5):
        assert cat.changes(after=0)["seq"] == 1
    assert Counting.reads == 1                      # read once, then served from memory
    cat.add_version("t", "ds_2", 1, label="second")
    assert cat.changes(after=1)["events"][0]["version"] == 2   # a write is seen at once


def test_history_says_what_changed_with_code_and_undos(client):
    T = {"X-Engine-Tenant": "org-hist"}

    def ds(rows):
        return client.post("/v2/datasets", json={"name": "h", "rows": rows}, headers=T).json()["id"]

    def add(base, label, **extra):
        r = client.post("/v2/catalog/datasets/h/versions", headers=T, json={"dataset_id": ds([{"a": 1}]), "base": base, "label": label, **extra})
        assert r.status_code == 200, r.text
        return r.json()["version"]

    add(None, "import")
    add(1, "drop column b", surface="studio", operation={"op": "drop_columns", "params": {"columns": ["b"]}},
        code="df = df.drop(columns=['b'])", code_language="python")
    add(2, "only 2026", surface="notebook", code="df = df[df.year == 2026]", code_language="python", inputs={"calendar": 3, "h": 9})
    h = client.get("/v2/catalog/datasets/h/history?from=1", headers=T).json()
    assert [s["version"] for s in h["steps"]] == [2, 3] and h["undone"] == [] and h["common"] == 1
    assert h["steps"][0]["code"] == "df = df.drop(columns=['b'])" and h["steps"][0]["codeLanguage"] == "python"
    assert h["steps"][1]["inputs"] == {"calendar": 3}                     # never itself
    # Undo back to v2, then a new line of work: v3 was undone on the way to v4.
    client.post("/v2/catalog/datasets/h/head", headers=T, json={"version": 2, "base": 3})
    add(2, "fill gaps")
    h = client.get("/v2/catalog/datasets/h/history?from=3", headers=T).json()
    assert [s["version"] for s in h["steps"]] == [4] and [u["version"] for u in h["undone"]] == [3] and h["common"] == 2
    assert client.get("/v2/catalog/datasets/h/history?from=1&to=9", headers=T).status_code == 404
    snap = client.get("/v2/catalog/datasets/h", headers=T).json()
    assert snap["versions"][2]["inputs"] == {"calendar": 3}


def test_lineage_flags_models_trained_on_an_older_version(tmp_path):
    from engine.catalog import Catalog
    from engine.storage import LocalStorage

    cat = Catalog(LocalStorage(str(tmp_path)))
    cat.add_version("churn", "ds_a", None, label="import")
    cat.add_version("churn", "ds_b", 1, label="cleaned")
    lin = cat.lineage(models=[{"id": "m1", "name": "churn-model", "version": 3, "trainedOn": {"dataset": "ds_a"}},
                              {"id": "m2", "trainedOn": {"dataset": "ds_b"}}, {"id": "m3", "trainedOn": {"dataset": "elsewhere"}}])
    assert [(m["id"], m["trainedOn"], m["now"], m["outOfDate"]) for m in lin["models"]] == [("m1", 1, 2, True), ("m2", 2, 2, False)]
    # A cycle (a table made from one made from it) doesn't hang the order.
    cat.add_version("a", "ds_c", None, label="x", inputs={"b": 1})
    cat.add_version("b", "ds_d", None, label="y", inputs={"a": 1})
    assert sorted(cat.lineage()["order"]) == ["a", "b", "churn"]
