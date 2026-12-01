"""Notebook SQL over the workspace catalog, and notebooks stored per workspace."""
T = {"X-Engine-Tenant": "org-nbsql"}
OTHER = {"X-Engine-Tenant": "org-nbsql-other"}


def table(client, name, rows, base=None, headers=T):
    ds = client.post("/v2/datasets", json={"name": name, "rows": rows}, headers=headers).json()["id"]
    r = client.post(f"/v2/catalog/datasets/{name}/versions", headers=headers, json={"dataset_id": ds, "base": base, "label": "set"})
    assert r.status_code == 200, r.text
    return r.json()["version"]


def q(client, sql, headers=T, **extra):
    return client.post("/v2/catalog/query", headers=headers, json={"sql": sql, **extra})


def test_join_across_named_tables_reports_versions(client):
    table(client, "sales", [{"customer_id": 1, "amount": 10.0}, {"customer_id": 2, "amount": 5.0}, {"customer_id": 1, "amount": 2.5}])
    table(client, "customers", [{"id": 1, "region": "north"}, {"id": 2, "region": "south"}])
    r = q(client, "SELECT c.region, SUM(s.amount) AS revenue FROM sales s JOIN customers c ON s.customer_id = c.id "
                  "GROUP BY c.region ORDER BY revenue DESC")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["columns"] == ["region", "revenue"] and body["rows"] == [{"region": "north", "revenue": 12.5},
                                                                        {"region": "south", "revenue": 5.0}]
    assert body["read"] == {"sales": 1, "customers": 1} and body["where"] == "cloud" and len(body["types"]) == 2


def test_pinned_versions_and_latest(client):
    table(client, "metrics", [{"v": 1}])
    table(client, "metrics", [{"v": 1}, {"v": 2}], base=1)
    assert q(client, "SELECT COUNT(*) AS n FROM metrics").json()["rows"] == [{"n": 2}]
    pinned = q(client, "SELECT COUNT(*) AS n FROM metrics", versions={"metrics": 1}).json()
    assert pinned["rows"] == [{"n": 1}] and pinned["read"] == {"metrics": 1}


def test_read_only_and_clear_errors(client):
    table(client, "safe", [{"a": 1}])
    for bad in ["DROP TABLE safe", "SELECT 1; SELECT 2", "COPY safe TO '/tmp/x.csv'", "SELECT * FROM read_csv('/etc/passwd')",
                "ATTACH 'x.db'", "INSERT INTO safe VALUES (2)"]:
        r = q(client, bad)
        assert r.status_code == 400, bad
    r = q(client, "SELECT * FROM nowhere")
    assert r.status_code == 400 and "no table named" in r.json()["detail"]


def test_limit_and_truncation(client):
    table(client, "big", [{"i": i} for i in range(50)])
    r = q(client, "SELECT * FROM big", limit=10).json()
    assert len(r["rows"]) == 10 and r["truncated"] is True


def test_save_as_creates_a_notebook_version_with_its_sql(client):
    table(client, "orders", [{"x": i} for i in range(10)])
    seq = client.get("/v2/catalog/changes", headers=T).json()["seq"]
    r = q(client, "SELECT * FROM orders WHERE x >= 5", save_as="orders", save_base=1, save_label="Kept x ≥ 5", origin="nb-1").json()
    assert r["saved"]["name"] == "orders" and r["saved"]["version"] == 2 and r["saved"]["rows"] == 5
    v = client.get("/v2/catalog/datasets/orders?version=2", headers=T).json()
    assert v["surface"] == "notebook" and v["code"] == "SELECT * FROM orders WHERE x >= 5" and v["label"] == "Kept x ≥ 5"
    ev = client.get(f"/v2/catalog/changes?after={seq}", headers=T).json()["events"]
    assert any(e["kind"] == "dataset.version" and e["origin"] == "nb-1" for e in ev)
    # Building on an old version is refused, as everywhere.
    stale = q(client, "SELECT * FROM orders", save_as="orders", save_base=1)
    assert stale.status_code == 409 and stale.json()["code"] == "version_conflict"


def test_tables_are_private_to_the_workspace(client):
    table(client, "secret_tbl", [{"s": 1}])
    assert q(client, "SELECT * FROM secret_tbl", headers=OTHER).status_code == 400


NB = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"studio": {"kind": "sql"}},
      "cells": [{"cell_type": "code", "source": "SELECT 1", "metadata": {"language": "sql"}, "outputs": [], "execution_count": None}]}


def test_notebook_storage_with_revisions(client):
    r = client.post("/v2/notebooks", headers=T, json={"name": "Churn analysis", "notebook": NB})
    assert r.status_code == 200, r.text
    nb = r.json()
    assert nb["revision"] == 1 and nb["cells"] == 1
    got = client.get(f"/v2/notebooks/{nb['id']}", headers=T).json()
    assert got["notebook"]["cells"][0]["source"] == "SELECT 1"
    r = client.put(f"/v2/notebooks/{nb['id']}", headers=T, json={"name": "Churn analysis", "notebook": NB, "base_revision": 1})
    assert r.json()["revision"] == 2
    stale = client.put(f"/v2/notebooks/{nb['id']}", headers=T, json={"name": "x", "notebook": NB, "base_revision": 1})
    assert stale.status_code == 409 and stale.json()["code"] == "notebook_conflict"
    assert any(n["id"] == nb["id"] for n in client.get("/v2/notebooks", headers=T).json())
    assert client.get(f"/v2/notebooks/{nb['id']}", headers=OTHER).status_code == 404
    bad = client.post("/v2/notebooks", headers=T, json={"name": "x", "notebook": {"cells": []}})
    assert bad.status_code == 422
    assert client.delete(f"/v2/notebooks/{nb['id']}", headers=T).status_code == 200
    assert client.get(f"/v2/notebooks/{nb['id']}", headers=T).status_code == 404


def test_notebooks_say_their_language(client):
    py = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}},
          "cells": [{"cell_type": "code", "source": "1 + 1", "metadata": {}, "outputs": [], "execution_count": None}]}
    r_nb = {**py, "metadata": {"kernelspec": {"name": "ir", "language": "R", "display_name": "R"}}}
    a = client.post("/v2/notebooks", headers=T, json={"name": "Py", "notebook": py}).json()
    b = client.post("/v2/notebooks", headers=T, json={"name": "R one", "notebook": r_nb}).json()
    c = client.post("/v2/notebooks", headers=T, json={"name": "SQL one", "notebook": NB}).json()
    assert (a["language"], b["language"], c["language"]) == ("python", "r", "sql")
    langs = {n["name"]: n["language"] for n in client.get("/v2/notebooks", headers=T).json()}
    assert langs["Py"] == "python" and langs["R one"] == "r" and langs["SQL one"] == "sql"
    assert client.get(f"/v2/notebooks/{b['id']}", headers=T).json()["language"] == "r"


def test_lineage_and_refresh_downstream(client):
    """orders → order_totals (SQL) → top_regions (SQL); a model and a notebook cell on orders.
    A new orders version puts everything downstream out of date; refreshing in order fixes it."""
    H = {"X-Engine-Tenant": "org-lineage"}
    table(client, "orders", [{"region": "N", "amount": 10}, {"region": "S", "amount": 5}, {"region": "N", "amount": 1}], headers=H)
    assert q(client, "SELECT region, SUM(amount) AS total FROM orders GROUP BY region", headers=H,
             save_as="order_totals", save_label="totals").status_code == 200
    assert q(client, "SELECT region FROM order_totals WHERE total > 6", headers=H, save_as="top_regions").status_code == 200
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}},
          "cells": [{"cell_type": "code", "id": "c1", "source": "df = studio.table('orders')", "outputs": [], "execution_count": 1,
                     "metadata": {"studio": {"reads": {"orders": 1}}}},
                    {"cell_type": "code", "id": "c2", "source": "old = studio.table('orders', version=1)", "outputs": [], "execution_count": 2,
                     "metadata": {"studio": {"kept": {"orders": 1}}}}]}
    client.post("/v2/notebooks", headers=H, json={"name": "Orders work", "notebook": nb})
    lin = client.get("/v2/catalog/lineage", headers=H).json()
    assert lin["order"] == ["orders", "order_totals", "top_regions"] and lin["outOfDate"] == []
    t = {x["name"]: x for x in lin["tables"]}
    assert t["order_totals"]["inputs"] == {"orders": 1} and t["order_totals"]["refreshable"] is True
    assert lin["notebooks"][0]["outOfDateCells"] == 0

    table(client, "orders", [{"region": "N", "amount": 10}, {"region": "S", "amount": 50}], base=1, headers=H)
    lin = client.get("/v2/catalog/lineage", headers=H).json()
    t = {x["name"]: x for x in lin["tables"]}
    assert lin["outOfDate"] == ["order_totals", "top_regions"]
    assert t["order_totals"]["staleInputs"] == [{"name": "orders", "used": 1, "now": 2}]
    assert t["top_regions"]["staleInputs"] == [] and t["top_regions"]["upstreamOutOfDate"] == ["order_totals"]
    assert lin["notebooks"][0]["outOfDateCells"] == 1 and lin["notebooks"][0]["cells"] == ["c1"]   # the kept read isn't

    # Update downstream, inputs first: the engine re-runs each table's SQL on the latest versions.
    r = client.post("/v2/catalog/datasets/order_totals/refresh", headers=H, json={"base": 1}).json()
    assert r["version"] == 2 and r["read"] == {"orders": 2} and r["label"] == "Refreshed: orders v1 → v2"
    assert client.get("/v2/catalog/lineage", headers=H).json()["outOfDate"] == ["top_regions"]
    client.post("/v2/catalog/datasets/top_regions/refresh", headers=H, json={})
    assert client.get("/v2/catalog/lineage", headers=H).json()["outOfDate"] == []
    rows = q(client, "SELECT * FROM top_regions ORDER BY region", headers=H).json()["rows"]
    assert rows == [{"region": "N"}, {"region": "S"}]                       # S now totals 50: real data
    # Refusals: a stale base, and a table that SQL didn't make.
    assert client.post("/v2/catalog/datasets/order_totals/refresh", headers=H, json={"base": 1}).json()["code"] == "version_conflict"
    assert client.post("/v2/catalog/datasets/orders/refresh", headers=H, json={}).json()["code"] == "not_refreshable"


def test_projects_are_revision_checked_and_join_the_lineage(client):
    H = {"X-Engine-Tenant": "org-proj"}
    table(client, "sales", [{"x": 1}], headers=H)
    assert client.get("/v2/projects/sales", headers=H).json() == {"name": "sales", "revision": 0, "project": {}}
    proj = {"pins": [{"id": "p1", "title": "Revenue", "tableVersion": 1}], "dashboards": [{"id": "d1", "name": "Main", "tableVersion": 1}], "runs": []}
    r = client.put("/v2/projects/sales", headers=H, json={"project": proj, "base_revision": 0, "origin": "tab-a"})
    assert r.status_code == 200 and r.json()["revision"] == 1
    stale = client.put("/v2/projects/sales", headers=H, json={"project": proj, "base_revision": 0})
    assert stale.status_code == 409 and stale.json()["code"] == "project_conflict"
    assert client.get("/v2/projects", headers=H).json()[0] == {**client.get("/v2/projects", headers=H).json()[0], "name": "sales", "pins": 1, "dashboards": 1, "runs": 0}
    ev = client.get("/v2/catalog/changes", headers=H).json()["events"]
    assert any(e["kind"] == "project.saved" and e["name"] == "sales" and e["origin"] == "tab-a" for e in ev)
    lin = client.get("/v2/catalog/lineage", headers=H).json()
    assert lin["dashboards"] == [{"table": "sales", "now": 1, "items": 2, "outOfDate": []}]
    table(client, "sales", [{"x": 2}], base=1, headers=H)            # the table moves on: the dashboard was built on v1
    lin = client.get("/v2/catalog/lineage", headers=H).json()
    assert [(i["kind"], i["builtOn"]) for i in lin["dashboards"][0]["outOfDate"]] == [("pin", 1), ("dashboard", 1)]
    # Private to the workspace, and names must be table names.
    assert client.get("/v2/projects/sales", headers={"X-Engine-Tenant": "org-other"}).json()["revision"] == 0
    assert client.put("/v2/projects/no%20pe", headers=H, json={"project": {}}).status_code == 422
