"""Usage limits per plan: two meters (AI, Studio) with a 5-hour and a weekly window, the owner's
rules for a person (plan, multiplier, own numbers, until), resets, extra usage, and the notices people
get about each change. The studio counts; the engine keeps the shared record."""
import time

import pytest

from engine.owner import owner_key
from engine.usage import (
    DEFAULT_TIERS,
    SESSION_MS,
    WEEK_MS,
    apply_delta,
    base_tier,
    clean_policy,
    effective,
    meters_view,
    new_entry,
    usage_key,
)


@pytest.fixture()
def owner(monkeypatch):
    monkeypatch.setenv("ENGINE_TOKEN", "t" * 40)
    return {"X-Engine-Token": "t" * 40, "X-Owner-Key": owner_key("t" * 40), "X-Engine-User": "deepak@example.com"}


def now_ms():
    return time.time() * 1000


def test_one_person_however_the_address_is_written():
    assert usage_key("email:John.Smith+promo@Gmail.com") == "email:johnsmith@gmail.com"
    assert usage_key("email:j.o.h.n.smith@googlemail.com") == "email:johnsmith@gmail.com"
    assert usage_key("email:ana+x@example.com") == "email:ana@example.com"
    assert usage_key("email:a.na@example.com") == "email:a.na@example.com"        # dots matter outside Gmail
    assert usage_key("https://sso|123") == "https://sso|123"
    assert base_tier("anon-abc") == "guest" and base_tier("email:x@mailinator.com") == "guest" and base_tier("email:x@example.com") == "free"


def test_windows_start_at_first_use_and_end_on_time():
    e, t = new_entry(), 1_000_000.0
    apply_delta(e, "studio", 10, 0, t)
    apply_delta(e, "studio", 5, 0, t + 60_000)
    assert e["studio"]["s"] == [t, 15] and e["studio"]["w"] == [t, 15]
    apply_delta(e, "studio", 2, 0, t + SESSION_MS)                   # a new 5-hour window; the week goes on
    assert e["studio"]["s"] == [t + SESSION_MS, 2] and e["studio"]["w"][1] == 17
    apply_delta(e, "studio", 1, 0, t + WEEK_MS)                      # and a new week
    assert e["studio"]["w"] == [t + WEEK_MS, 1]
    apply_delta(e, "studio", -50, 0, t + WEEK_MS + 1)               # a refund never goes below zero
    assert e["studio"]["w"][1] == 0
    fresh = new_entry()
    apply_delta(fresh, "studio", 2, 0, t)
    view = meters_view(fresh, {"ai5h": 1, "aiWeek": 2, "studio5h": 100, "studioWeek": 400}, t + 1)
    assert view["studio"]["s"]["pct"] == 2 and view["studio"]["s"]["resetsAt"] == t + SESSION_MS
    assert view["ai"]["s"] == {"pct": 0, "resetsAt": None, "used": 0, "limit": 1}


def test_the_owners_rule_changes_a_persons_limits():
    p = clean_policy({"people": {"email:a@x.com": {"tier": "pro", "scale": 2}, "email:b@x.com": {"limits": {"ai5h": 0.5}},
                                 "email:c@x.com": {"tier": "pro", "until": 1}}, "tiers": {"free": {"studio5h": -5}}})
    assert p["tiers"]["free"]["studio5h"] == 0                       # clipped, never negative
    tier, lim, _ = effective(p, "email:a@x.com")
    assert tier == "pro" and lim["studio5h"] == 1600 and lim["notebooks"] == 6
    assert effective(p, "email:b@x.com")[1]["ai5h"] == 0.5
    assert effective(p, "email:c@x.com")[0] == "free"                # an ended rule no longer applies
    assert effective(clean_policy({"people": {"k": {"tier": "unlimited"}}}), "k")[1] is None


def test_sync_merges_counts_from_every_server_and_ignores_counts_from_before_a_reset(client, owner):
    t = now_ms() - 10_000
    k = "email:sync@example.com"
    r = client.post("/v2/owner/usage/sync", json={"deltas": [{"k": k, "m": "studio", "a": 4, "t": t}, {"k": k, "m": "ai", "a": 0.01, "t": t},
                                                             {"k": "__all__", "m": "ai", "a": 5}, {"k": k, "m": "bogus", "a": 1}]}, headers=owner)
    led = r.json()["ledger"]
    assert led[k]["studio"]["s"][1] == 4 and led[k]["ai"]["w"][1] == 0.01
    client.post("/v2/owner/usage/sync", json={"deltas": [{"k": k, "m": "studio", "a": 3, "t": t + 1000}]}, headers=owner)   # another server
    person = client.get("/v2/owner/usage/person", params={"acct": k}, headers=owner).json()
    assert person["meters"]["studio"]["s"]["used"] == 7 and person["tier"] == "free" and person["limits"]["studio5h"] == 50

    client.post("/v2/owner/usage/person", json={"acct": k, "reset": {"meters": ["studio"], "windows": ["s", "w"]}}, headers=owner)
    late = client.post("/v2/owner/usage/sync", json={"deltas": [{"k": k, "m": "studio", "a": 9, "t": t + 2000}]}, headers=owner).json()
    assert late["ledger"][k]["studio"]["s"] is None                  # counted before the reset: ignored
    assert late["ledger"][k]["ai"]["w"][1] == 0.01                   # AI wasn't reset


def test_sync_keeps_rewarded_entries_for_180_days(client, owner):
    from engine.owner import store

    now = now_ms()
    day = 86_400_000
    x0 = {"ai": 0, "studio": 0}
    seed = {
        "rew9": {"seen": now - 9 * day, "x": x0, "rw": 40},
        "rew181": {"seen": now - 181 * day, "x": x0, "rw": 40},
        "rewEdge": {"seen": now - 180 * day + 60_000, "x": x0, "rw": 40},        # just inside 180 days: kept (only older goes)
        "rew181gift": {"seen": now - 181 * day, "x": {"ai": 0, "studio": 2}, "rw": 40},   # extra usage left: kept as before
        "rw0": {"seen": now - 9 * day, "x": x0, "rw": 0},                       # rw 0 is no rw
        "plain9": {"seen": now - 9 * day, "x": x0},
        "plain7": {"seen": now - 7 * day, "x": x0},
    }
    store().update("usage.json", lambda doc: (doc.clear(), doc.update(seed)))
    led = client.post("/v2/owner/usage/sync", json={"deltas": [{"k": "k", "m": "ai", "a": 1, "t": now - 1000}]}, headers=owner).json()["ledger"]
    assert sorted(k for k in led if not k.startswith("__")) == ["k", "plain7", "rew181gift", "rew9", "rewEdge"]
    assert led["rew9"]["rw"] == 40


def test_sync_reads_a_non_numeric_rw_as_no_earned_units(client, owner):
    from engine.owner import store

    now = now_ms()
    day = 86_400_000
    x0 = {"ai": 0, "studio": 0}
    seed = {
        "rwText": {"seen": now - 9 * day, "x": x0, "rw": "40"},
        "rwBool": {"seen": now - 9 * day, "x": x0, "rw": True},
        "rwList": {"seen": now - 9 * day, "x": x0, "rw": [1]},
        "rwNull": {"seen": now - 9 * day, "x": x0, "rw": None},
        "rwFloat": {"seen": now - 9 * day, "x": x0, "rw": 2.5},
    }
    store().update("usage.json", lambda doc: (doc.clear(), doc.update(seed)))
    res = client.post("/v2/owner/usage/sync", json={"deltas": [{"k": "k", "m": "ai", "a": 1, "t": now - 1000}]}, headers=owner)
    assert res.status_code == 200
    assert sorted(k for k in res.json()["ledger"] if not k.startswith("__")) == ["k", "rwFloat"]


def test_owner_changes_reach_the_person_as_notices(client, owner):
    acct = "email:Nia.B+work@gmail.com"
    client.post("/v2/owner/events", json={"events": [{"kind": "seen", "t": now_ms() - 5000, "acct": acct, "name": "Nia", "email": "nia@x.com"}]}, headers=owner)
    p = client.post("/v2/owner/usage/person", json={"acct": acct, "tier": "pro", "message": "Thanks for the feedback!"}, headers=owner).json()["person"]
    assert p["tier"] == "pro" and p["key"] == "email:niab@gmail.com" and p["name"] == "Nia"
    p = client.post("/v2/owner/usage/person", json={"acct": acct, "scale": 0.5}, headers=owner).json()["person"]
    assert p["limits"]["studio5h"] == 400
    p = client.post("/v2/owner/usage/person", json={"acct": acct, "extra": {"ai": 2}}, headers=owner).json()["person"]
    assert p["meters"]["ai"]["extra"] == pytest.approx(1.2)          # two 5-hour allowances of Pro × 0.5
    client.post("/v2/owner/usage/person", json={"acct": acct, "reset": {}}, headers=owner)

    n = client.get("/v2/owner/notices", params={"acct": acct}, headers=owner).json()
    titles = [x["title"] for x in n["notices"]]
    assert titles[:4] == ["AI and Studio usage reset", "You got extra usage", "Your usage limits were lowered", "Your plan is now Pro"]
    assert "Thanks for the feedback!" in n["notices"][3]["body"] and n["unread"] == 4
    first = n["notices"][0]["id"]
    assert client.post("/v2/owner/notices/read", json={"acct": acct, "ids": [first]}, headers=owner).json()["unread"] == 3
    assert client.post("/v2/owner/notices/read", json={"acct": acct}, headers=owner).json()["unread"] == 0

    p = client.post("/v2/owner/usage/person", json={"acct": acct, "tier": None, "scale": None}, headers=owner).json()["person"]
    assert p["tier"] == "free" and p["rule"] is None                 # back to the plan they'd have anyway
    assert client.get("/v2/owner/notices", params={"acct": acct}, headers=owner).json()["notices"][0]["title"] == "Your plan is now Free"

    audit = client.get("/v2/owner/audit", headers=owner).json()["audit"]
    assert any(e["action"] == "usage" and e["target"] == acct for e in audit)


def test_plans_policy_and_reset_for_everyone(client, owner):
    pol = client.post("/v2/owner/usage/policy", json={"tiers": {"free": {"studio5h": 120}}, "units": {"automl": 12}, "people": {"x": {"tier": "pro"}}},
                      headers=owner).json()["policy"]
    assert pol["tiers"]["free"]["studio5h"] == 120 and pol["tiers"]["free"]["studioWeek"] == 200 and pol["units"]["automl"] == 12
    assert "x" not in pol["people"]                                  # people's rules only change one by one
    assert client.get("/v2/owner/state", headers=owner).json()["usage"]["tiers"]["free"]["studio5h"] == 120

    t = now_ms() - 1000
    acct = "email:every@example.com"
    client.post("/v2/owner/events", json={"events": [{"kind": "seen", "t": t - 5000, "acct": acct}]}, headers=owner)
    client.post("/v2/owner/usage/sync", json={"deltas": [{"k": acct, "m": "ai", "a": 0.09, "t": t}]}, headers=owner)
    client.post("/v2/owner/usage/reset-all", json={"meters": ["ai"], "windows": ["s"], "message": "Sorry for the outage."}, headers=owner)
    late = client.post("/v2/owner/usage/sync", json={"deltas": [{"k": "email:new@example.com", "m": "ai", "a": 1, "t": t}]}, headers=owner).json()
    assert late["ledger"][acct]["ai"]["s"] is None and late["ledger"][acct]["ai"]["w"][1] == 0.09
    assert late["ledger"]["email:new@example.com"]["ai"]["s"] is None   # a newcomer's count from before the reset doesn't count either
    n = client.get("/v2/owner/notices", params={"acct": acct}, headers=owner).json()
    assert n["notices"][0]["title"] == "AI usage reset for everyone" and "Sorry for the outage." in n["notices"][0]["body"]

    view = client.get("/v2/owner/usage", headers=owner).json()
    assert view["policy"]["tiers"]["free"]["studio5h"] == 120 and view["globalReset"]
    assert all(not r["key"].startswith("__") for r in view["rows"])


def test_usage_is_owner_only(client, owner):
    tok = {"X-Engine-Token": owner["X-Engine-Token"]}
    for method, path in (("get", "/v2/owner/usage"), ("post", "/v2/owner/usage/sync"), ("get", "/v2/owner/notices?acct=a")):
        assert getattr(client, method)(path, headers=tok, **({"json": {}} if method == "post" else {})).status_code == 403


def test_default_tiers_match_studio():
    assert DEFAULT_TIERS["free"] == {"ai5h": 0.05, "aiWeek": 0.25, "studio5h": 50, "studioWeek": 200, "notebooks": 1, "uploadMb": 50, "schedules": 0}
    assert DEFAULT_TIERS["guest"] == {"ai5h": 0, "aiWeek": 0, "studio5h": 8, "studioWeek": 15, "notebooks": 0, "uploadMb": 5, "schedules": 0}
