"""The studio's server writes the owner area's documents itself (ownerData.ts), so the engine only
starts for real work. These are documents it wrote (tests/fixtures/studio_owner_docs.json, made by
src/utils/ownerData.test.ts); the engine's owner views must read them exactly as their own."""
import json
from pathlib import Path

import pytest

from engine import owner as owner_mod
from engine.owner import OwnerStore, fingerprint
from engine.storage import LocalStorage

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "studio_owner_docs.json").read_text())
ANA = "email:ana@example.com"


@pytest.fixture()
def store(tmp_path, monkeypatch):
    base = LocalStorage(str(tmp_path))
    for key, text in FIXTURE["docs"].items():
        base.put(f"_owner/{key}", text.encode())
    monkeypatch.setattr(owner_mod.time, "time", lambda: FIXTURE["T0"] / 1000)
    return OwnerStore(base)


def test_people_from_the_studios_batches(store):
    users = store.user_list()["users"]
    ana = next(u for u in users if u["acct"] == ANA)
    assert ana["name"] == "Ana" and ana["provider"] == "google" and ana["city"] == "Pune"
    assert ana["runs"] == 1 and ana["errors"] == 1 and ana["devices"] == 1
    detail = store.user_detail(ANA)
    assert detail["devices"][0]["id"] == "d1" and detail["places"][0]["city"] == "Pune"
    assert detail["aiToday"]["usd"] == pytest.approx(0.0125)


def test_errors_without_a_fingerprint_group_as_the_engines_own(store):
    issues = store.issues(status="all")["issues"]
    nan = [i for i in issues if "Input contains NaN" in i["message"]]
    assert len(nan) == 1 and nan[0]["count"] == 2 and nan[0]["users"] == 2
    assert nan[0]["id"] == fingerprint("studio", "POST /api/eda 500 — Input contains NaN in column 'age' (60 rows)")


def test_ai_spending_and_usage_windows(store):
    ai = store.ai(days=1)
    assert ai["spentByUser"][ANA] == pytest.approx(0.0125) and ai["today"]["calls"] == 1
    view = store.usage_view()
    row = next(r for r in view["rows"] if r["key"] == ANA)
    assert row["meters"]["studio"]["s"]["pct"] > 0
    assert store.usage_sync([])["ledger"][ANA]["studio"]["w"][1] == 3


def test_notices_and_reservations(store):
    got = store.notices(ANA)
    assert [n["id"] for n in got["notices"]] == ["n1"] and got["unread"] == 0
    assert store.reservations(ANA)["mine"]["plan"] == "pro"
    assert store.reservations()["plans"]["pro"] == 1


def test_the_engine_keeps_writing_the_studios_documents(store):
    # The engine's own writes go on top of what the studio wrote (same documents, same checks).
    store.usage_sync([{"k": ANA, "m": "studio", "a": 1, "t": FIXTURE["T0"]}])
    assert store.usage_sync([])["ledger"][ANA]["studio"]["w"][1] == 4
    store.add([{"kind": "seen", "t": FIXTURE["T0"], "acct": ANA, "device": "d3"}])
    assert set(store.users()[ANA]["devices"]) == {"d1", "d3"}
