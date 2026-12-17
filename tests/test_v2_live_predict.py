"""DSS Live predictions: live.runout, live.gaps and live.pattern."""
import os
import uuid
from urllib.parse import urlparse

import numpy as np
import pytest
from conftest import run

from engine.capabilities.live_watch import _runout_days

LIVE_PG = os.environ.get("ENGINE_TEST_POSTGRES_URL")
NOW = "2026-03-01T10:20:00Z"


def spec(**kw):
    s = {"source": {"table": "sales"}, "time_column": "at", "bucket": "1h", "measure": {"agg": "sum", "column": "qty"},
         "lookback_days": 14}
    s.update(kw)
    return s


# ---- pure parts ----------------------------------------------------------------------------------------

def test_runout_day_is_the_first_day_the_total_reaches_stock():
    cum = np.cumsum([10.0, 10, 10, 10])
    assert _runout_days(25, cum) == 3
    assert _runout_days(40, cum) == 4
    assert _runout_days(41, cum) is None


def shape(direction="down", change=-60.0, z=-9.0, peak=2, segs=(("country", "HU", 0.9),), **kw):
    return {"direction": direction, "change_pct": change, "z": z, "buckets_to_peak": peak,
            "segments": [{"dimension": d, "value": v, "share": s} for d, v, s in segs], **kw}


def test_pattern_names_the_earlier_incident_with_the_same_shape(client):
    r = run(client, "live.pattern", current=shape(), past=[
        shape(id="a", opened_at="2026-02-10T09:00:00Z", change=-55, z=-8.5),
        shape(id="b", opened_at="2026-02-01T09:00:00Z", direction="up", change=40, z=6),
        shape(id="c", opened_at="2026-01-20T09:00:00Z", segs=(("country", "DE", 0.9),)),
    ])
    assert r["ok"] is True and r["compared"] == 3
    assert r["match"]["id"] == "a" and r["match"]["similarity"] >= 0.85
    assert [x["id"] for x in r["closest"]][0] == "a"


def test_pattern_needs_the_same_direction_and_a_close_shape(client):
    r = run(client, "live.pattern", current=shape(), past=[
        shape(id="b", opened_at="2026-02-01T09:00:00Z", direction="up", change=60, z=9),
        shape(id="c", opened_at="2026-01-20T09:00:00Z", change=-5, z=-4.1, peak=40, segs=(("country", "DE", 1.0),)),
    ])
    assert r["match"] is None
    assert run(client, "live.pattern", current=shape(), past=[])["match"] is None


def test_runout_needs_exactly_one_stock(client):
    r = run(client, "live.runout", engine="postgresql", host="db.example.com", database="x", user="u", spec=spec())
    assert r["ok"] is False and r["error"] == "invalid"
    r = run(client, "live.runout", engine="postgresql", host="db.example.com", database="x", user="u",
            spec=spec(measure={"agg": "avg", "column": "qty"}), stock_value=10)
    assert r["ok"] is False and r["error"] == "not_additive"


def test_predictions_refuse_private_hosts(client):
    r = run(client, "live.runout", engine="postgresql", host="127.0.0.1", database="x", user="u", spec=spec(), stock_value=5)
    assert r["ok"] is False and r["error"] == "private_host"
    r = run(client, "live.gaps", engine="postgresql", host="127.0.0.1", database="x", user="u", spec=spec(), entity_column="customer")
    assert r["ok"] is False and r["error"] == "private_host"


def test_gaps_rejects_unsafe_names(client):
    resp = client.post("/v2/run/live.gaps", json={"params": {"engine": "postgresql", "host": "db.example.com", "database": "x",
                                                             "user": "u", "spec": spec(), "entity_column": 'c"; drop table x; --'}})
    assert resp.status_code in (400, 422)


# ---- against a real Postgres ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def shop():
    if not LIVE_PG:
        pytest.skip("needs ENGINE_TEST_POSTGRES_URL")
    import psycopg
    db = "pred_" + uuid.uuid4().hex[:8]
    admin = psycopg.connect(LIVE_PG, autocommit=True)
    admin.execute(f"CREATE DATABASE {db}")
    with psycopg.connect(LIVE_PG.rsplit("/", 1)[0] + "/" + db, autocommit=True) as c:
        c.execute("CREATE TABLE sales (id serial, at timestamptz, customer text, qty numeric, amount numeric, status text)")
        # 60 days: 100 units a day on weekdays, 40 on weekends, spread over the day.
        c.execute("""
            INSERT INTO sales (at, customer, qty, amount, status)
            SELECT d + interval '9 hours', 'walk-in', CASE WHEN extract(isodow from d) >= 6 THEN 40 ELSE 100 END, 0, 'paid'
            FROM generate_series(timestamptz '2025-12-31Z', timestamptz '2026-02-28Z', interval '1 day') d""")
        c.execute("INSERT INTO sales (at, customer, qty, amount, status) VALUES ('2026-02-20 09:00Z', 'walk-in', 999999, 0, 'test')")
        # Customers: acme orders every 3 days but stopped 20 days ago; bolt every 3 days until today;
        # cora every 10 days with a last order 12 days ago (normal for her); dot has only 3 orders.
        c.execute("""INSERT INTO sales (at, customer, qty, amount, status)
            SELECT timestamptz '2025-12-01Z' + (k * 3 || ' days')::interval, 'acme', 1, 500, 'paid' FROM generate_series(0, 23) k""")
        c.execute("""INSERT INTO sales (at, customer, qty, amount, status)
            SELECT timestamptz '2025-12-02Z' + (k * 3 || ' days')::interval, 'bolt', 1, 900, 'paid' FROM generate_series(0, 29) k""")
        c.execute("""INSERT INTO sales (at, customer, qty, amount, status)
            SELECT timestamptz '2025-12-08Z' + (k * 10 || ' days')::interval, 'cora', 1, 50, 'paid' FROM generate_series(0, 7) k""")
        c.execute("""INSERT INTO sales (at, customer, qty, amount, status)
            SELECT timestamptz '2025-12-01Z' + (k * 2 || ' days')::interval, 'dot', 1, 9000, 'paid' FROM generate_series(0, 2) k""")
        c.execute("CREATE TABLE stock (sku text, on_hand numeric)")
        c.execute("INSERT INTO stock VALUES ('a', 250), ('b', 50), ('old', 100000)")
    yield db
    admin.execute(f"DROP DATABASE {db} WITH (FORCE)")
    admin.close()


def conn(db):
    u = urlparse(LIVE_PG)
    return dict(engine="postgresql", host=u.hostname, port=u.port, database=db, user=u.username,
                password=u.password or "", ssl_mode="disable")


@pytest.fixture
def allow_local(monkeypatch):
    import engine.capabilities.data_connectors as dc
    monkeypatch.setattr(dc, "_public_host", lambda host: None)


PAID = [{"column": "status", "op": "=", "value": "paid"}, {"column": "customer", "op": "=", "value": "walk-in"}]


def test_runout_reads_the_stock_and_names_the_day(client, shop, allow_local):
    stock = {"table": "stock", "column": "on_hand", "filters": [{"column": "sku", "op": "in", "value": ["a", "b"]}]}
    r = run(client, "live.runout", now=NOW, spec=spec(filters=PAID), stock=stock, horizon_days=7, **conn(shop))
    assert r["ok"] is True and r["stock"] == 300 and r["today"] == "2026-03-01"
    assert r["state"] == "runs_out"
    # Sunday 1 March is a 40-unit day, then 100s: 40, 140, 240, 340 -> the fourth day, Wednesday 4 March.
    assert r["likely_day"] in ("2026-03-03", "2026-03-04", "2026-03-05")
    assert r["earliest_day"] <= r["likely_day"] <= (r["latest_day"] or "9999")
    assert r["days_left"] == (np.datetime64(r["likely_day"]) - np.datetime64("2026-03-01")).astype(int)
    assert len(r["forecast"]) == 14 and all(f["total_low"] <= f["total"] <= f["total_high"] for f in r["forecast"])
    assert r["models"] == ["seasonal_naive", "ets", "theta"]


def test_runout_is_safe_when_stock_lasts(client, shop, allow_local):
    r = run(client, "live.runout", now=NOW, spec=spec(filters=PAID), stock_value=100000, **conn(shop))
    assert r["ok"] is True and r["state"] == "safe" and r["likely_day"] is None


def test_runout_learns_with_little_history(client, shop, allow_local):
    r = run(client, "live.runout", now="2026-01-10T00:00:00Z", spec=spec(filters=PAID), stock_value=500, **conn(shop))
    assert r["ok"] is True and r["state"] == "learning"


def test_runout_names_a_missing_table(client, shop, allow_local):
    r = run(client, "live.runout", now=NOW, spec=spec(filters=PAID), stock={"table": "nope", "column": "x"}, **conn(shop))
    assert r["ok"] is False and r["error"] == "schema"


def test_gaps_finds_the_customer_who_went_quiet(client, shop, allow_local):
    r = run(client, "live.gaps", now=NOW, spec=spec(filters=[{"column": "status", "op": "=", "value": "paid"}]),
            entity_column="customer", value_column="amount", history_days=120, **conn(shop))
    assert r["ok"] is True and r["as_of"] == "2026-03-01"
    names = [q["entity"] for q in r["quiet"]]
    assert names == ["acme"]                       # bolt is on time, cora's gap is normal for her, dot is too new
    acme = r["quiet"][0]
    assert acme["usual_gap_days"] == 3 and acme["current_gap_days"] > 2 * 3 and acme["last_seen"] == "2026-02-08"
    assert acme["value"] == 24 * 500 and acme["events"] == 24
    assert r["entities_checked"] == 4              # walk-in, acme, bolt, cora


def test_gaps_names_a_missing_column(client, shop, allow_local):
    r = run(client, "live.gaps", now=NOW, spec=spec(), entity_column="nope", **conn(shop))
    assert r["ok"] is False and r["error"] == "schema"
