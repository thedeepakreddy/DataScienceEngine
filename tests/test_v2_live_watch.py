"""DSS Live: live.check and live.preview against a real Postgres."""
import os
import uuid
from urllib.parse import urlparse

import pytest
from conftest import run

LIVE_PG = os.environ.get("ENGINE_TEST_POSTGRES_URL")
NOW = "2026-03-01T10:20:00Z"   # the last finished hourly bucket is 09:00-10:00


def spec(**kw):
    s = {"source": {"table": "orders"}, "time_column": "at", "bucket": "1h",
         "measure": {"agg": "count"}, "dimensions": ["country"], "lookback_days": 14}
    s.update(kw)
    return s


def test_refuses_private_hosts(client):
    r = run(client, "live.check", engine="postgresql", host="127.0.0.1", database="x", user="u", spec=spec())
    assert r["ok"] is False and r["error"] == "private_host" and "private" in r["message"]


def test_rejects_unsafe_names(client):
    resp = client.post("/v2/run/live.check", json={"params": {"engine": "postgresql", "host": "db.example.com", "database": "x",
                                                              "user": "u", "spec": spec(time_column='at"; drop table x; --')}})
    assert resp.status_code in (400, 422)


@pytest.fixture(scope="module")
def shop():
    if not LIVE_PG:
        pytest.skip("needs ENGINE_TEST_POSTGRES_URL")
    import psycopg
    db = "live_" + uuid.uuid4().hex[:8]
    admin = psycopg.connect(LIVE_PG, autocommit=True)
    admin.execute(f"CREATE DATABASE {db}")
    with psycopg.connect(LIVE_PG.rsplit("/", 1)[0] + "/" + db, autocommit=True) as c:
        c.execute("CREATE TABLE orders (id serial, at timestamptz, country text, amount numeric, status text)")
        # 14 days of hourly orders with a daily rhythm; HU and DE every hour.
        c.execute("""
            INSERT INTO orders (at, country, amount, status)
            SELECT h + (k || ' minutes')::interval, CASE WHEN k % 2 = 0 THEN 'HU' ELSE 'DE' END, 10 + k, 'paid'
            FROM generate_series(timestamptz '2026-02-15 10:00Z', timestamptz '2026-03-01 08:00Z', interval '1 hour') h,
                 generate_series(0, (20 + 10 * sin(extract(hour from h) / 24.0 * 2 * pi()))::int) k""")
        # The judged hour (09:00): HU stops completely, DE as usual.
        c.execute("""INSERT INTO orders (at, country, amount, status)
            SELECT timestamptz '2026-03-01 09:00Z' + (k || ' minutes')::interval, 'DE', 10, 'paid'
            FROM generate_series(1, 25, 2) k""")
        # An unfinished bucket that must be ignored.
        c.execute("INSERT INTO orders (at, country, amount, status) SELECT timestamptz '2026-03-01 10:05Z', 'HU', 1, 'paid' FROM generate_series(1, 500)")
        c.execute("INSERT INTO orders (at, country, amount, status) VALUES ('2026-03-01 09:30Z', 'HU', 5, 'test')")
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


def test_check_finds_the_drop_and_names_the_country(client, shop, allow_local):
    r = run(client, "live.check", now=NOW, spec=spec(filters=[{"column": "status", "op": "=", "value": "paid"}]), **conn(shop))
    assert r["ok"] is True and r["state"] == "ok"
    assert r["bucket_end"] == "2026-03-01T10:00:00Z"
    assert r["actual"] == 13                      # only DE's 13 orders; the 500 in the open bucket are ignored
    assert r["direction"] == "down" and r["z"] <= -4 and r["change_pct"] < -30
    assert r["lower"] < r["expected"] < r["upper"]
    top = r["top"][0]
    assert top["dimension"] == "country" and top["spread"] is False
    assert top["values"][0]["value"] == "HU" and top["values"][0]["actual"] == 0
    assert r["history_days"] >= 13 and r["rows_read"] > 0
    assert len(r["recent"]) == 3


def test_a_normal_hour_is_quiet(client, shop, allow_local):
    r = run(client, "live.check", now="2026-02-28T15:10:00Z", spec=spec(), **conn(shop))
    assert r["ok"] is True and r["state"] == "ok" and abs(r["z"]) < 4 and r["top"] == []


def test_learning_with_little_history(client, shop, allow_local):
    r = run(client, "live.check", now="2026-02-16T12:10:00Z", spec=spec(), **conn(shop))
    assert r["state"] == "learning" and r["alert_z"] == 8


def test_avg_has_no_attribution_and_sum_works(client, shop, allow_local):
    a = run(client, "live.check", now=NOW, spec=spec(measure={"agg": "avg", "column": "amount"}), **conn(shop))
    assert a["ok"] is True and a["top"] == []
    s = run(client, "live.preview", now=NOW, spec=spec(measure={"agg": "sum", "column": "amount"}), **conn(shop))
    assert s["ok"] is True and s["preview"] is True and len(s["series"]) > 24


def test_missing_column_is_a_schema_error(client, shop, allow_local):
    r = run(client, "live.check", now=NOW, spec=spec(time_column="created"), **conn(shop))
    assert r["ok"] is False and r["error"] == "schema"


def test_empty_window_is_no_data(client, shop, allow_local):
    r = run(client, "live.check", now="2025-01-01T00:00:00Z", spec=spec(), **conn(shop))
    assert r["ok"] is True and r["state"] == "no_data" and r["actual"] is None


def test_noisy_series_rarely_alerts_and_a_real_drop_does():
    """Pure judging on Poisson counts: false alarms stay rare, a halving is caught."""
    import numpy as np
    from datetime import datetime, timedelta, timezone
    from engine.capabilities.live_watch import WatchParams, _judge

    rng = np.random.default_rng(7)
    end = datetime(2026, 3, 1, 10, tzinfo=timezone.utc)
    start = end - timedelta(days=14)
    hours = [start + timedelta(hours=i) for i in range(14 * 24)]
    lam = [200 + 80 * np.sin(h.hour / 24 * 2 * np.pi) for h in hours]
    p = WatchParams(engine="postgresql", host="h", database="d", user="u", spec=spec(dimensions=[]))
    alarms = 0
    for trial in range(40):
        counts = rng.poisson(lam)
        r = _judge(p, [(None, list(zip([h.replace(tzinfo=None) for h in hours], counts)))], start, end)
        alarms += abs(r["z"]) >= 4
    assert alarms <= 2
    counts = rng.poisson(lam)
    counts[-1] = counts[-1] // 2
    r = _judge(p, [(None, list(zip([h.replace(tzinfo=None) for h in hours], counts)))], start, end)
    assert r["z"] <= -4 and r["direction"] == "down"


def test_drill_names_the_value_that_moved(client, shop, allow_local):
    r = run(client, "live.drill", now=NOW, dimension="country", spec=spec(dimensions=[]), **conn(shop))
    assert r["ok"] is True and r["state"] == "ok" and r["compare"] == "usual"
    assert r["gap"] < 0 and r["actual"] < r["expected"]
    hu = r["values"][0]
    assert hu["value"] == "HU" and hu["actual"] == 1 and hu["share"] > 0.5 and hu["change_pct"] < -90   # one "test" order
    p = run(client, "live.drill", now=NOW, dimension="status", window_buckets=3, compare="previous", spec=spec(), **conn(shop))
    assert p["ok"] is True and p["window_buckets"] == 3 and {v["value"] for v in p["values"]} >= {"paid"}


def test_drill_refuses_avg_and_unknown_columns(client, shop, allow_local):
    a = run(client, "live.drill", now=NOW, dimension="country", spec=spec(measure={"agg": "avg", "column": "amount"}), **conn(shop))
    assert a["ok"] is False and a["error"] == "not_additive"
    s = run(client, "live.drill", now=NOW, dimension="nope", spec=spec(), **conn(shop))
    assert s["ok"] is False and s["error"] == "schema"
