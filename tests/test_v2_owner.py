"""The owner's area: only the studio's server (with the key derived from the engine token) can use it;
it counts users, usage and errors from recorded events, flags abuse, and keeps the owner's decisions."""
import time

import pytest

from engine.owner import fingerprint, owner_key


@pytest.fixture()
def owner(monkeypatch):
    monkeypatch.setenv("ENGINE_TOKEN", "t" * 40)
    return {"X-Engine-Token": "t" * 40, "X-Owner-Key": owner_key("t" * 40), "X-Engine-User": "deepak@example.com"}


def now_ms():
    return time.time() * 1000


def test_only_the_studio_server_gets_in(client, owner):
    tok = {"X-Engine-Token": owner["X-Engine-Token"]}
    assert client.get("/v2/owner/overview", headers=tok).status_code == 403              # the engine token alone isn't enough
    assert client.get("/v2/owner/overview", headers={**tok, "X-Owner-Key": "x"}).status_code == 403
    assert client.get("/v2/owner/overview", headers={**owner, "X-Engine-Token": "wrong"}).status_code == 401
    assert client.get("/v2/owner/overview", headers=owner).status_code == 200         # no workspace header needed


def test_users_usage_errors_and_flags_from_events(client, owner):
    t = now_ms()
    events = [
        {"kind": "seen", "t": t, "acct": "email:ana@example.com", "name": "Ana", "email": "ana@example.com", "provider": "google",
         "device": "d1", "city": "Pune", "country": "IN", "browser": "Chrome", "os": "macOS"},
        {"kind": "seen", "t": t, "acct": "email:bo@mailinator.com", "email": "bo@mailinator.com", "provider": "email", "device": "d1", "country": "DE"},
        {"kind": "seen", "t": t, "acct": "email:cy@example.com", "email": "cy@example.com", "provider": "github", "device": "d1", "country": "US"},
        {"kind": "use", "t": t, "acct": "email:ana@example.com", "what": "engine:ml.automl", "ok": True, "ms": 400},
        {"kind": "use", "t": t, "acct": "email:ana@example.com", "what": "ai", "ok": True},
        {"kind": "error", "t": t, "acct": "email:ana@example.com", "service": "engine", "message": "ml.automl: Input contains NaN in column 'tenure' (418 rows)"},
        {"kind": "error", "t": t, "acct": "email:cy@example.com", "service": "engine", "message": "ml.automl: Input contains NaN in column 'age' (60 rows)"},
        {"kind": "bogus", "t": t},
    ]
    r = client.post("/v2/owner/events", json={"events": events}, headers=owner)
    assert r.json() == {"stored": 7}

    ov = client.get("/v2/owner/overview", headers=owner).json()
    assert ov["kpis"]["users"] >= 3 and ov["kpis"]["online"] >= 3 and ov["kpis"]["errors24h"] >= 2
    assert ("IN", 1) in [tuple(c) for c in ov["countries"]] or any(c[0] == "IN" for c in ov["countries"])
    assert ov["methods"].get("google", 0) >= 1

    users = client.get("/v2/owner/users", params={"q": "ana"}, headers=owner).json()["users"]
    assert users[0]["name"] == "Ana" and users[0]["runs"] >= 1 and users[0]["ai"] >= 1 and users[0]["city"] == "Pune"

    detail = client.get("/v2/owner/users/email:ana@example.com", headers=owner).json()
    assert detail["devices"][0]["id"] == "d1"
    assert set(detail["sharedDeviceWith"]) >= {"email:bo@mailinator.com", "email:cy@example.com"}

    issues = client.get("/v2/owner/issues", headers=owner).json()["issues"]
    nan = [i for i in issues if "Input contains NaN" in i["message"]]
    assert len(nan) == 1 and nan[0]["count"] >= 2 and nan[0]["users"] >= 2          # grouped, whatever the column or count

    flags = client.get("/v2/owner/flags", headers=owner).json()["flags"]
    kinds = {f["kind"] for f in flags}
    assert "Many accounts, one device" in kinds and "Throwaway email" in kinds


def test_owner_actions_are_kept_and_logged(client, owner):
    client.post("/v2/owner/events", json={"events": [{"kind": "seen", "t": now_ms(), "acct": "anon-abc", "device": "d9"}]}, headers=owner)
    r = client.post("/v2/owner/actions", json={"action": "suspend", "target": "anon-abc", "reason": "bot", "scope": "all"}, headers=owner)
    assert r.json()["suspended"]["anon-abc"]["reason"] == "bot"
    st = client.get("/v2/owner/state", headers=owner).json()
    assert st["suspended"]["anon-abc"]["by"] == "deepak@example.com"
    client.post("/v2/owner/actions", json={"action": "announce", "text": "Maintenance at 2am", "on": True}, headers=owner)
    assert client.get("/v2/owner/state", headers=owner).json()["announcement"]["text"] == "Maintenance at 2am"
    client.post("/v2/owner/actions", json={"action": "unsuspend", "target": "anon-abc"}, headers=owner)
    assert "anon-abc" not in client.get("/v2/owner/state", headers=owner).json()["suspended"]
    audit = client.get("/v2/owner/audit", headers=owner).json()["audit"]
    assert [a["action"] for a in audit[:3]] == ["unsuspend", "announce", "suspend"]
    issue = fingerprint("engine", "x")
    client.post("/v2/owner/actions", json={"action": "issue", "target": issue, "status": "resolved"}, headers=owner)
    assert client.post("/v2/owner/actions", json={"action": "nope", "target": "x"}, headers=owner).status_code == 400


def test_fingerprints_ignore_numbers_ids_and_quoted_values():
    assert fingerprint("engine", "NaN in column 'a' (3 rows) id 9f8e7d6c5b") == fingerprint("engine", "NaN in column 'b' (70 rows) id 0a1b2c3d4e")
    assert fingerprint("engine", "x") != fingerprint("studio", "x")


def test_people_on_the_map(client, owner):
    t = now_ms()
    events = [
        {"kind": "seen", "t": t, "acct": "email:map1@example.com", "device": "m1", "city": "Lyon", "country": "FR", "lat": 45.7641, "lon": 4.8357},
        {"kind": "seen", "t": t, "acct": "email:map2@example.com", "device": "m2", "city": "Lyon", "country": "FR", "lat": 45.76, "lon": 4.84},
        {"kind": "seen", "t": t - 3 * 86_400_000, "acct": "email:map3@example.com", "device": "m3", "city": "Lyon", "country": "FR", "lat": 45.8, "lon": 4.8},
        {"kind": "error", "t": t, "acct": "email:map2@example.com", "service": "browser", "message": "map test"},
        {"kind": "seen", "t": t, "acct": "email:nomap@example.com", "device": "m4", "country": "FR"},
    ]
    assert client.post("/v2/owner/events", json={"events": events}, headers=owner).json()["stored"] == 5
    pts = client.get("/v2/owner/overview", headers=owner).json()["points"]
    lyon = [p for p in pts if p["label"] == "Lyon, FR"]
    assert lyon == [{"lat": 45.8, "lon": 4.8, "n": 3, "online": 2, "errors": 1, "label": "Lyon, FR"}]   # rounded, never exact


def test_old_events_are_dropped_not_counted_as_now(client, owner):
    t = now_ms()
    r = client.post("/v2/owner/events", json={"events": [{"kind": "seen", "t": t - 9 * 86_400_000, "acct": "email:old@example.com"},
                                                         {"kind": "seen", "t": t + 3_600_000, "acct": "email:future@example.com"}]}, headers=owner)
    assert r.json() == {"stored": 1}
    users = client.get("/v2/owner/users", params={"q": "future"}, headers=owner).json()["users"]
    assert users[0]["last"] <= now_ms()


def test_profile_picture_is_kept(client, owner):
    client.post("/v2/owner/events", json={"events": [{"kind": "seen", "t": now_ms(), "acct": "email:pic@example.com", "avatar": "panda"}]}, headers=owner)
    assert client.get("/v2/owner/users", params={"q": "pic@"}, headers=owner).json()["users"][0]["avatar"] == "panda"
    assert client.get("/v2/owner/users/email:pic@example.com", headers=owner).json()["avatar"] == "panda"


def test_ai_settings_are_cleaned_merged_and_logged(client, owner):
    st = client.get("/v2/owner/state", headers=owner).json()["ai"]
    assert st["routes"] == ["claude", "arc", "gemini"] and st["model"] == "claude-haiku-5-5" and st["dailyUsd"] is None
    r = client.post("/v2/owner/actions", json={"action": "ai", "target": "ai", "settings": {
        "routes": ["arc", "claude", "nope", "arc"], "dailyUsd": "0.5", "userDailyUsd": 0.05, "effort": "huge",
        "users": {"email:ana@example.com": 0.2, "anon-x": 1}}}, headers=owner)
    ai = r.json()["ai"]
    assert ai["routes"] == ["arc", "claude"] and ai["dailyUsd"] == 0.5 and ai["userDailyUsd"] == 0.05 and ai["effort"] == "low"
    assert ai["users"] == {"email:ana@example.com": 0.2, "anon-x": 1.0}
    # One person's limit changes without the others'; null removes it.
    ai = client.post("/v2/owner/actions", json={"action": "ai", "target": "ai", "settings": {"users": {"anon-x": None, "anon-y": -3}}},
                     headers=owner).json()["ai"]
    assert ai["users"] == {"email:ana@example.com": 0.2, "anon-y": 0.0} and ai["routes"] == ["arc", "claude"]
    assert client.get("/v2/owner/state", headers=owner).json()["ai"]["by"] == "deepak@example.com"
    assert client.get("/v2/owner/audit", headers=owner).json()["audit"][0]["action"] == "ai"


def test_ai_spending_adds_up_reported_costs(client, owner):
    t = now_ms()
    calls = [
        {"kind": "ai", "t": t, "acct": "email:ana@example.com", "route": "claude", "feature": "plan", "usd": 0.0004, "tin": 900, "tout": 400, "tcr": 6000, "tcw": 0, "ok": True},
        {"kind": "ai", "t": t, "acct": "email:ana@example.com", "route": "claude", "feature": "code", "usd": 0.0003, "tin": 1500, "tout": 300, "tcr": 0, "tcw": 0, "ok": True},
        {"kind": "ai", "t": t, "acct": "anon-z", "route": "gemini", "feature": "plan", "usd": 0, "ok": False},
    ]
    client.post("/v2/owner/events", json={"events": calls}, headers=owner)
    ai = client.get("/v2/owner/ai", headers=owner).json()
    assert ai["today"]["calls"] >= 3 and ai["today"]["failed"] >= 1
    assert abs(ai["spentByUser"]["email:ana@example.com"] - 0.0007) < 1e-9
    assert ai["today"]["cacheRead"] >= 6000 and 0 < ai["today"]["cacheShare"] < 1
    assert {r["key"] for r in ai["routes"]} >= {"claude", "gemini"} and any(f["key"] == "code" for f in ai["features"])
    assert len(ai["series"]) == 14 and ai["series"][-1]["calls"] >= 3
    detail = client.get("/v2/owner/users/email:ana@example.com", headers=owner).json()
    assert detail["aiToday"]["calls"] == 2 and abs(detail["aiToday"]["usd"] - 0.0007) < 1e-9
    assert all(a["kind"] != "ai" for a in detail["activity"])          # calls are counted here, not listed as activity


def test_plan_reservations_are_kept_one_per_person(client, owner):
    client.post("/v2/owner/events", headers=owner, json={"events": [{"kind": "seen", "t": now_ms(), "acct": "email:ana@example.com", "name": "Ana", "country": "IN"}]})
    post = lambda body: client.post("/v2/owner/reservations", headers=owner, json=body)  # noqa: E731
    assert post({"acct": "email:ana@example.com", "plan": "pro"}).json()["reservation"]["plan"] == "pro"
    assert post({"acct": "email:bo@example.com", "plan": "team", "name": "Bo", "email": "bo@example.com"}).status_code == 200
    assert post({"acct": "email:cy@example.com", "plan": "gold"}).status_code == 400          # only real plans
    assert client.post("/v2/owner/reservations", headers={"X-Engine-Token": owner["X-Engine-Token"]}, json={"acct": "x", "plan": "pro"}).status_code == 403
    first = client.get("/v2/owner/reservations?acct=email:ana@example.com", headers=owner).json()["mine"]["first"]
    post({"acct": "email:ana@example.com", "plan": "team"})                                     # changing plan keeps one row
    r = client.get("/v2/owner/reservations?acct=email:ana@example.com", headers=owner).json()
    assert r["total"] == 2 and r["plans"] == {"pro": 0, "team": 2} and r["monthlyUsd"] == 98
    assert r["mine"]["plan"] == "team" and r["mine"]["first"] == first
    ana = next(x for x in r["rows"] if x["acct"] == "email:ana@example.com")
    assert ana["name"] == "Ana" and ana["country"] == "IN"                                       # from what the studio saw
    assert sum(d["reserved"] for d in r["series"]) == 2
    post({"acct": "email:bo@example.com", "plan": None})                                         # cancelled
    r = client.get("/v2/owner/reservations", headers=owner).json()
    assert r["total"] == 1 and r["mine"] is None and r["prices"] == {"pro": 19, "team": 49}


def test_person_page_shows_what_they_signed_up_for(client, owner):
    """A plan reservation and a Maya Live spot both show on the person's page, so the owner can find them."""
    acct = "email:dee@example.com"
    client.post("/v2/owner/events", headers=owner, json={"events": [{"kind": "seen", "t": now_ms(), "acct": acct, "name": "Dee"}]})
    page = lambda: client.get(f"/v2/owner/users/{acct}", headers=owner).json()  # noqa: E731
    assert page()["reservation"] is None and page()["mayaSpot"] is None
    client.post("/v2/owner/reservations", headers=owner, json={"acct": acct, "plan": "team"})
    assert page()["reservation"]["plan"] == "team"
    from engine import owner as owner_mod                                 # the studio writes this file itself
    owner_mod._s().update("maya-waitlist.json", lambda d: d.update({acct: {"email": "dee@example.com", "at": 5, "status": "waiting"}}))
    assert page()["mayaSpot"] == {"status": "waiting", "at": 5, "invitedAt": None}


def test_ai_app_calls_in_overview(client, owner):
    t = now_ms()
    events = [
        {"kind": "mcp", "t": t, "acct": "email:ana@example.com", "app": "Claude", "plan": "Pro", "tool": "stats_compare", "ok": True, "ms": 300},
        {"kind": "mcp", "t": t, "acct": "email:ana@example.com", "app": "Claude", "plan": "Pro", "tool": "list_datasets", "ok": True, "ms": 20},
        {"kind": "mcp", "t": t, "acct": "email:dee@example.com", "app": "ChatGPT", "plan": "Ultra", "tool": "ml_automl", "ok": False, "ms": 900},
    ]
    assert client.post("/v2/owner/events", json={"events": events}, headers=owner).json() == {"stored": 3}
    m = client.get("/v2/owner/overview", headers=owner).json()["mcp"]
    assert m["calls"] >= 3 and m["people"] >= 2 and m["failed"] >= 1
    apps = dict(m["apps"])
    assert apps["Claude"] >= 2 and apps["ChatGPT"] >= 1
    assert dict(m["plans"])["Ultra"] >= 1 and dict(m["tools"])["ml_automl"] >= 1
