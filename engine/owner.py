"""The owner's view of the whole service: who uses it, from where, what they use, what fails,
what looks like abuse, and the owner's own decisions (suspensions, notes, issue status,
the announcement).

Only the studio's server can reach it: every /v2/owner request must carry `X-Owner-Key`, which
is derived from ENGINE_TOKEN (so it needs no new secret, and a browser can never know it). The
studio's proxy never forwards browser requests here.

Storage: under `_owner/` on the engine's root storage, outside every workspace.
- events/<day>/<time>-<id>.jsonl   append-only batches (sessions, usage, errors, limits, owner actions), written
                                   by the engine and by the studio's server (ownerData.ts, same format)
- users.json                       one entry per account or anonymous workspace (updated with each batch)
- state.json                       suspensions, notes, issue status, dismissed flags, announcement, AI settings
- rollup/<day>.json                a finished day's totals, computed once

Numbers here are counts of recorded events; nothing is estimated or written by AI.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
import time
import traceback
import uuid
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from .core import EngineError
from .tenancy import PrefixedStorage
from .usage import MAX_NOTICES as _MAX_NOTICES
from .usage import (
    METER_FIELDS,
    METERS,
    WINDOWS,
    base_tier,
    clean_policy,
    clean_rule,
    describe_change,
    describe_extra,
    describe_reset,
    effective,
    entry_of,
    meters_view,
    notice,
    reset,
    usage_key,
)
from .usage import apply_delta as _apply_delta

log = logging.getLogger("engine.owner")
ROOT = "_owner"
MAX_BATCH = 2000
REWARD_KEEP_MS = 180 * 86_400_000   # usage entries with earned units (rw > 0) are kept this long after last seen
KINDS = {"seen", "use", "error", "limit", "owner", "ai", "mcp"}   # "ai": one AI call, with its tokens and cost; "mcp": one AI app tool call
# The paid plans people can reserve before payments exist, with their monthly price per person (US dollars).
PLANS = {"pro": 19, "team": 49}
DISPOSABLE = {"mailinator.com", "guerrillamail.com", "10minutemail.com", "tempmail.com", "temp-mail.org", "yopmail.com", "trashmail.com",
              "sharklasers.com", "getnada.com", "dispostable.com", "maildrop.cc", "throwawaymail.com", "fakeinbox.com", "mintemail.com"}
# What raises a flag (shown on the Abuse page as "Rules").
# The AI routes the studio can use, and what the owner may set for them (see ai_settings()).
AI_ROUTES = ("claude", "arc", "gemini")
AI_DEFAULTS = {"routes": ["claude", "arc", "gemini"], "model": "claude-haiku-5-5", "effort": "low",
               "dailyUsd": None, "userDailyUsd": None, "users": {}}
RULES = {
    "heavy_runs_24h": 500, "heavy_ai_24h": 2000, "shared_device_accounts_7d": 3,
    "network_workspaces_24h": 10, "rate_limited_1h": 100,
}


def owner_key(token: str | None) -> str:
    """The key the studio's server sends; derived from the engine token."""
    return hashlib.sha256(f"{token or ''}:owner".encode()).hexdigest()


def _day(ms: float) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=UTC).strftime("%Y-%m-%d")


def _clip(v: Any, n: int) -> Any:
    return v[:n] if isinstance(v, str) else v


def fingerprint(service: str, message: str) -> str:
    """The same error, whatever its numbers, ids or quoted values."""
    m = re.sub(r"0x[0-9a-f]+|\b[0-9a-f]{8,}\b|\d+(\.\d+)?", "#", message.lower())
    m = re.sub(r"(['\"“”]).*?\1", "'…'", m)
    return hashlib.sha1(f"{service}|{m[:300]}".encode()).hexdigest()[:16]


class OwnerStore:
    def __init__(self, base) -> None:
        self.s = PrefixedStorage(base, ROOT)
        self._cache: dict[str, list[dict]] = {}
        self._lock = threading.Lock()

    # -------------------------------------------------------------- documents
    def _doc(self, key: str, default: dict) -> tuple[dict, str | None]:
        raw, token = self.s.get_versioned(key)
        return (json.loads(raw) if raw else default), token

    def update(self, key: str, change, default: dict | None = None) -> dict:
        """Read-change-write with a revision check, retried (several instances may write)."""
        for _ in range(8):
            doc, token = self._doc(key, json.loads(json.dumps(default or {})))
            change(doc)
            if self.s.put_if(key, json.dumps(doc).encode(), token):
                return doc
            time.sleep(0.05)
        raise EngineError("Owner data is busy; try again.", 409, "busy")

    def state(self) -> dict:
        doc, _ = self._doc("state.json", {})
        for k in ("suspended", "notes", "issues", "dismissed"):
            doc.setdefault(k, {})
        doc.setdefault("announcement", {"text": "", "on": False})
        doc["ai"] = ai_settings(doc.get("ai"))
        doc["usage"] = clean_policy(doc.get("usage"))
        return doc

    def users(self) -> dict:
        return self._doc("users.json", {})[0]

    # -------------------------------------------------------------- events
    def add(self, events: list[dict]) -> int:
        clean: list[dict] = []
        now = time.time() * 1000
        for e in events[:MAX_BATCH]:
            if not isinstance(e, dict) or e.get("kind") not in KINDS:
                continue
            t = float(e.get("t") or now)
            if t < now - 7 * 86_400_000:
                continue                      # too old to be true (a queue that waited a week): not counted as now
            t = min(t, now)                   # a clock ahead of ours
            e = {k: _clip(v, 8000 if k == "stack" else 600) for k, v in e.items() if v is not None and k != "t"}
            e["t"] = t
            if e["kind"] == "error":
                e["fp"] = fingerprint(str(e.get("service", "studio")), str(e.get("message", "")))
            clean.append(e)
        if not clean:
            return 0
        by_day: dict[str, list[dict]] = defaultdict(list)
        for e in clean:
            by_day[_day(e["t"])].append(e)
        for day, evs in by_day.items():
            key = f"events/{day}/{int(now):013d}-{uuid.uuid4().hex[:8]}.jsonl"
            self.s.put(key, "\n".join(json.dumps(e, separators=(",", ":")) for e in evs).encode())
        self._index_users([e for e in clean if e.get("acct")])
        return len(clean)

    def _index_users(self, events: list[dict]) -> None:
        if not events:
            return

        def change(doc: dict) -> None:
            for e in events:
                u = doc.setdefault(e["acct"], {"first": e["t"], "last": e["t"], "devices": {}, "places": {}})
                u["first"] = min(u["first"], e["t"])
                u["last"] = max(u["last"], e["t"])
                for k in ("name", "email", "provider", "ws", "avatar"):
                    if e.get(k):
                        u[k] = e[k]
                if e.get("device"):
                    d = u["devices"].setdefault(e["device"], {"first": e["t"]})
                    d.update({k: e[k] for k in ("browser", "os", "mobile", "city", "country") if e.get(k) is not None})
                    d["last"] = max(d.get("last", 0), e["t"])
                    if len(u["devices"]) > 30:
                        oldest = min(u["devices"], key=lambda k: u["devices"][k].get("last", 0))
                        u["devices"].pop(oldest)
                if e.get("country"):
                    u["country"], u["city"] = e["country"], e.get("city")
                    if isinstance(e.get("lat"), (int, float)) and isinstance(e.get("lon"), (int, float)):
                        u["lat"], u["lon"] = round(float(e["lat"]), 1), round(float(e["lon"]), 1)
                    else:
                        u.pop("lat", None), u.pop("lon", None)
                    place = f"{e.get('city') or ''}|{e['country']}"
                    u["places"][place] = max(u["places"].get(place, 0), e["t"])
                    if len(u["places"]) > 20:
                        u["places"].pop(min(u["places"], key=u["places"].get))

        self.update("users.json", change)

    def events(self, since_ms: float, until_ms: float | None = None) -> list[dict]:
        """Every event in a time window, oldest first. Past days' files never change, so they are cached."""
        until_ms = until_ms or time.time() * 1000 + 60_000
        start = datetime.fromtimestamp(since_ms / 1000, tz=UTC).date()
        end = datetime.fromtimestamp(until_ms / 1000, tz=UTC).date()
        today = _day(time.time() * 1000)
        out: list[dict] = []
        day = start
        while day <= end:
            d = day.isoformat()
            for key in sorted(self.s.list(f"events/{d}")):
                cached = self._cache.get(key) if d != today else None
                if cached is None:
                    try:
                        cached = [json.loads(line) for line in self.s.get(key).decode().splitlines() if line.strip()]
                        # The studio's server writes its batches itself (ownerData.ts); an error's
                        # fingerprint is worked out here, so issues group the same way however it came.
                        for e in cached:
                            if e.get("kind") == "error" and not e.get("fp"):
                                e["fp"] = fingerprint(str(e.get("service", "studio")), str(e.get("message", "")))
                    except Exception:  # noqa: BLE001 - a damaged batch must not hide the rest
                        log.exception("owner events %s unreadable", key)
                        cached = []
                    if d != today:
                        with self._lock:
                            if len(self._cache) > 5000:
                                self._cache.clear()
                            self._cache[key] = cached
                out.extend(e for e in cached if since_ms <= e.get("t", 0) <= until_ms)
            day += timedelta(days=1)
        out.sort(key=lambda e: e.get("t", 0))
        return out

    # -------------------------------------------------------------- views
    def overview(self, days: int = 30) -> dict:
        now = time.time() * 1000
        evs = self.events(now - (days * 2) * 86_400_000)
        users = self.users()
        cur = [e for e in evs if e["t"] >= now - days * 86_400_000]
        prev = [e for e in evs if e["t"] < now - days * 86_400_000]
        series: dict[str, dict] = {}
        for i in range(days):
            d = _day(now - (days - 1 - i) * 86_400_000)
            series[d] = {"day": d, "active": set(), "signups": 0, "errors": 0, "uses": 0}
        for e in cur:
            row = series.get(_day(e["t"]))
            if not row:
                continue
            if e.get("acct"):
                row["active"].add(e["acct"])
            if e["kind"] == "error":
                row["errors"] += 1
            if e["kind"] == "use":
                row["uses"] += 1
        for acct, u in users.items():
            row = series.get(_day(u["first"]))
            if row:
                row["signups"] += 1
        day_ms = 86_400_000
        active_today = {e["acct"] for e in cur if e.get("acct") and e["t"] >= now - day_ms}
        online = {e["acct"] for e in cur if e.get("acct") and e["t"] >= now - 5 * 60_000}
        err24 = sum(1 for e in cur if e["kind"] == "error" and e["t"] >= now - day_ms)
        err_prev = sum(1 for e in evs if e["kind"] == "error" and now - 2 * day_ms <= e["t"] < now - day_ms)
        countries = Counter(u.get("country") for u in users.values() if u.get("country"))
        methods = Counter((u.get("provider") or "anonymous") for u in users.values())
        used = Counter(e.get("what") for e in cur if e["kind"] == "use" and e.get("what"))
        mcp = [e for e in cur if e["kind"] == "mcp"]
        active_cur = len({e["acct"] for e in cur if e.get("acct")})
        active_prev = len({e["acct"] for e in prev if e.get("acct")})
        return {
            "points": self.points(users, cur, now),
            "kpis": {
                "users": len(users), "signedIn": sum(1 for u in users.values() if u.get("provider")),
                "activeToday": len(active_today), "online": len(online), "active": active_cur, "activePrev": active_prev,
                "errors24h": err24, "errorsPrev24h": err_prev,
                "newUsers": sum(1 for u in users.values() if u["first"] >= now - days * day_ms),
            },
            "series": [{**r, "active": len(r["active"])} for r in series.values()],
            "countries": countries.most_common(10),
            "methods": dict(methods),
            "mostUsed": used.most_common(10),
            # AI apps (MCP): tool calls in the period, by app, plan and tool, and how many people used them.
            "mcp": {
                "calls": len(mcp), "people": len({e["acct"] for e in mcp if e.get("acct")}),
                "failed": sum(1 for e in mcp if e.get("ok") is False),
                "apps": Counter(str(e.get("app") or "AI app") for e in mcp).most_common(8),
                "plans": Counter(str(e.get("plan") or "?") for e in mcp).most_common(5),
                "tools": Counter(str(e.get("tool") or "?") for e in mcp).most_common(8),
            },
            "attention": [{"level": "high", "where": "errors", "text": f"{i['message'][:90]} — {i['users']} user{'s' if i['users'] != 1 else ''}"}
                          for i in self.issues(days=1)["issues"] if i["status"] == "new"][:3]
                         + [{"level": f["level"], "where": "abuse", "text": f"{f['kind']}: {f['who']}"} for f in self.flags(evs=cur)["flags"][:4]],
        }

    @staticmethod
    def points(users: dict, evs: list[dict], now: float) -> list[dict]:
        """People on the map: one point per city (rounded place), with how many are online and hit errors."""
        online = {e["acct"] for e in evs if e.get("acct") and e["t"] >= now - 5 * 60_000}
        erred = {e["acct"] for e in evs if e.get("acct") and e["kind"] == "error" and e["t"] >= now - 86_400_000}
        places: dict[tuple, dict] = {}
        for acct, u in users.items():
            if not isinstance(u.get("lat"), (int, float)) or not isinstance(u.get("lon"), (int, float)):
                continue
            p = places.setdefault((u["lat"], u["lon"]), {"lat": u["lat"], "lon": u["lon"], "n": 0, "online": 0, "errors": 0,
                                                          "label": ", ".join(x for x in (u.get("city"), u.get("country")) if x) or None})
            p["n"] += 1
            p["online"] += acct in online
            p["errors"] += acct in erred
        return sorted(places.values(), key=lambda p: -p["n"])[:400]

    def user_list(self, q: str = "", limit: int = 100, offset: int = 0, sort: str = "last") -> dict:
        now = time.time() * 1000
        users = self.users()
        st = self.state()
        evs = self.events(now - 30 * 86_400_000)
        runs: Counter = Counter()
        ai: Counter = Counter()
        errs: Counter = Counter()
        for e in evs:
            a = e.get("acct")
            if not a:
                continue
            if e["kind"] == "use":
                (ai if e.get("what") == "ai" else runs)[a] += 1
            elif e["kind"] == "error":
                errs[a] += 1
        risky = {}
        for f in self.flags(evs=evs)["flags"]:
            for a in f.get("accts", []):
                if f["level"] == "high" or risky.get(a) != "high":
                    risky[a] = f["level"]
        rows = []
        ql = q.lower().strip()
        for acct, u in users.items():
            row = {"acct": acct, "name": u.get("name"), "email": u.get("email"), "avatar": u.get("avatar"), "provider": u.get("provider") or "anonymous",
                   "city": u.get("city"), "country": u.get("country"), "first": u["first"], "last": u["last"],
                   "runs": runs[acct], "ai": ai[acct], "errors": errs[acct], "devices": len(u.get("devices", {})),
                   "risk": risky.get(acct, "low"), "suspended": st["suspended"].get(acct)}
            hay = " ".join(str(v) for v in (acct, row["name"], row["email"], row["city"], row["country"], row["provider"]) if v).lower()
            if not ql or ql in hay:
                rows.append(row)
        key = {"last": lambda r: -r["last"], "first": lambda r: -r["first"], "runs": lambda r: -r["runs"], "ai": lambda r: -r["ai"],
               "risk": lambda r: ({"high": 0, "medium": 1}.get(r["risk"], 2), -r["last"])}.get(sort, lambda r: -r["last"])
        rows.sort(key=key)
        return {"total": len(rows), "users": rows[offset:offset + limit]}

    def user_detail(self, acct: str) -> dict:
        u = self.users().get(acct)
        if not u:
            raise EngineError("No such user.", 404, "not_found")
        now = time.time() * 1000
        mine = [e for e in self.events(now - 30 * 86_400_000) if e.get("acct") == acct]
        evs = [e for e in mine if e["kind"] != "ai"]
        today = _day(now)
        ai_today = [e for e in mine if e["kind"] == "ai" and _day(e["t"]) == today]
        st = self.state()
        counts = Counter(("ai" if e.get("what") == "ai" else "runs") if e["kind"] == "use" else e["kind"] for e in evs)
        others = defaultdict(set)
        for e in self.events(now - 7 * 86_400_000):
            if e.get("device") and e.get("acct"):
                others[e["device"]].add(e["acct"])
        shared = sorted({a for d in u.get("devices", {}) for a in others.get(d, set())} - {acct})
        return {
            "acct": acct, **{k: u.get(k) for k in ("name", "email", "avatar", "provider", "ws", "city", "country", "first", "last")},
            "devices": [{"id": d, **v} for d, v in sorted(u.get("devices", {}).items(), key=lambda kv: -kv[1].get("last", 0))],
            "places": [{"city": p.split("|")[0] or None, "country": p.split("|")[1], "last": t} for p, t in sorted(u.get("places", {}).items(), key=lambda kv: -kv[1])],
            "counts": {"runs": counts["runs"], "ai": counts["ai"], "errors": counts["error"], "limited": counts["limit"]},
            "sharedDeviceWith": shared[:20],
            "activity": [{k: e.get(k) for k in ("t", "kind", "what", "ok", "ms", "service", "message", "city", "country")} for e in evs[-60:]][::-1],
            "suspended": st["suspended"].get(acct), "note": st["notes"].get(acct, ""),
            "aiToday": {"usd": sum(float(e.get("usd") or 0) for e in ai_today), "calls": len(ai_today),
                        "limit": st["ai"]["users"].get(acct), "defaultLimit": st["ai"]["userDailyUsd"]},
            "flags": [f for f in self.flags()["flags"] if acct in f.get("accts", [])],
            **self._signups(acct),
        }

    def _signups(self, acct: str) -> dict:
        """What this person signed up for before paying: a plan reservation (Sales) and a Maya Live
        early access spot (the studio writes maya-waitlist.json). Shown on their page so they're easy to find."""
        r = self._doc("reservations.json", {})[0].get(acct)
        w = self._doc("maya-waitlist.json", {})[0].get(acct)
        return {
            "reservation": {"plan": r["plan"], "at": r.get("at")} if isinstance(r, dict) and r.get("plan") in PLANS else None,
            "mayaSpot": {"status": w.get("status", "waiting"), "at": w.get("at"), "invitedAt": w.get("invitedAt")}
            if isinstance(w, dict) and isinstance(w.get("email"), str) else None,
        }

    def issues(self, days: int = 7, status: str = "open") -> dict:
        now = time.time() * 1000
        st = self.state()
        groups: dict[str, dict] = {}
        series: dict[str, Counter] = {}
        for i in range(days):
            series[_day(now - (days - 1 - i) * 86_400_000)] = Counter()
        for e in self.events(now - days * 86_400_000):
            if e["kind"] != "error":
                continue
            svc = e.get("service", "studio")
            if _day(e["t"]) in series:
                series[_day(e["t"])][svc] += 1
            g = groups.setdefault(e["fp"], {"id": e["fp"], "service": svc, "level": e.get("level", "error"), "message": e.get("message", ""),
                                             "count": 0, "accts": set(), "first": e["t"], "last": e["t"], "sample": e})
            g["count"] += 1
            g["last"] = max(g["last"], e["t"])
            g["first"] = min(g["first"], e["t"])
            if e.get("acct"):
                g["accts"].add(e["acct"])
            if e["t"] >= g["sample"]["t"]:
                g["sample"] = e
        users = self.users()
        out = []
        for g in groups.values():
            mark = st["issues"].get(g["id"], {})
            state_ = mark.get("status", "new")
            # A resolved issue that happens again after it was resolved is new again.
            if state_ == "resolved" and g["last"] > mark.get("at", 0):
                state_ = "new"
            g["status"] = state_
            g["users"] = len(g["accts"])
            g["names"] = [users.get(a, {}).get("name") or users.get(a, {}).get("email") or a for a in list(g["accts"])[:5]]
            g["version"] = g["sample"].get("version")
            del g["accts"]
            if status == "all" or (status == "open" and state_ != "resolved") or status == state_:
                out.append(g)
        out.sort(key=lambda g: ({"new": 0, "investigating": 1, "known": 2, "resolved": 3}.get(g["status"], 4), -g["last"]))
        return {"issues": out, "series": [{"day": d, **c} for d, c in series.items()]}

    def log(self, limit: int = 200, service: str = "", level: str = "", kinds: str = "error,limit,owner,use") -> dict:
        now = time.time() * 1000
        want = set(kinds.split(","))
        users = self.users()
        out = []
        for e in reversed(self.events(now - 2 * 86_400_000)):
            if e["kind"] not in want or (service and e.get("service", "studio" if e["kind"] != "use" else "") != service):
                continue
            if level and e.get("level", "info" if e["kind"] == "use" else "warn") != level:
                continue
            u = users.get(e.get("acct") or "", {})
            out.append({**{k: v for k, v in e.items() if k != "stack"}, "who": u.get("name") or u.get("email") or e.get("acct")})
            if len(out) >= limit:
                break
        return {"log": out}

    def flags(self, evs: list[dict] | None = None) -> dict:
        now = time.time() * 1000
        evs = evs if evs is not None else self.events(now - 7 * 86_400_000)
        st = self.state()
        users = self.users()
        name = lambda a: users.get(a, {}).get("name") or users.get(a, {}).get("email") or a  # noqa: E731
        place = lambda a: ", ".join(x for x in (users.get(a, {}).get("city"), users.get(a, {}).get("country")) if x)  # noqa: E731
        flags: list[dict] = []
        runs, ai, limited = Counter(), Counter(), Counter()
        dev_accts, net_ws = defaultdict(set), defaultdict(set)
        for e in evs:
            a = e.get("acct")
            if e["kind"] == "use" and a and e["t"] >= now - 86_400_000:
                (ai if e.get("what") == "ai" else runs)[a] += 1
            if e["kind"] == "limit" and a and e["t"] >= now - 3_600_000:
                limited[a] += 1
            if e.get("device") and a:
                dev_accts[e["device"]].add(a)
            if e["kind"] == "seen" and e.get("net") and a and a.startswith("anon-") and e["t"] >= now - 86_400_000:
                net_ws[e["net"]].add(a)
        for a in set(runs) | set(ai):
            if runs[a] >= RULES["heavy_runs_24h"] or ai[a] >= RULES["heavy_ai_24h"]:
                flags.append({"id": f"heavy:{a}", "kind": "Heavy usage", "level": "high", "accts": [a], "who": f"{name(a)}{f' ({place(a)})' if place(a) else ''}",
                              "detail": f"{runs[a]:,} analyses and {ai[a]:,} AI calls in 24 h."})
        for d, accts in dev_accts.items():
            if len(accts) >= RULES["shared_device_accounts_7d"]:
                flags.append({"id": f"device:{d}", "kind": "Many accounts, one device", "level": "medium", "accts": sorted(accts), "who": f"device {d[:8]}…",
                              "detail": f"{len(accts)} accounts used this browser in 7 days: {', '.join(name(a) for a in sorted(accts)[:4])}{' …' if len(accts) > 4 else ''}"})
        for n, ws in net_ws.items():
            if len(ws) >= RULES["network_workspaces_24h"]:
                flags.append({"id": f"net:{n}", "kind": "Many free workspaces, one network", "level": "high", "accts": sorted(ws), "who": n,
                              "detail": f"{len(ws)} anonymous workspaces from one network in 24 h."})
        for a, u in users.items():
            dom = (u.get("email") or "").rsplit("@", 1)[-1].lower()
            if dom in DISPOSABLE and u["last"] >= now - 7 * 86_400_000:
                flags.append({"id": f"disposable:{a}", "kind": "Throwaway email", "level": "medium", "accts": [a], "who": u.get("email"),
                              "detail": f"Signed in with a disposable email domain ({dom})."})
        for a, n in limited.items():
            if n >= RULES["rate_limited_1h"]:
                flags.append({"id": f"limits:{a}", "kind": "Hitting rate limits", "level": "low", "accts": [a], "who": name(a),
                              "detail": f"{n:,} requests refused by rate limits in the last hour."})
        flags = [f for f in flags if f["id"] not in st["dismissed"]]
        flags.sort(key=lambda f: {"high": 0, "medium": 1, "low": 2}[f["level"]])
        return {"flags": flags, "rules": RULES,
                "heaviest": [{"acct": a, "who": name(a), "ai": ai[a], "runs": runs[a]} for a, _ in (ai + runs).most_common(10)]}

    def ai(self, days: int = 14) -> dict:
        """What AI cost: today (UTC) in total and per person, by route and by feature, and per day.
        Every figure adds up the usage Claude reported for each call; ARC and Gemini calls count as calls."""
        now = time.time() * 1000
        today = _day(now)
        users = self.users()
        name = lambda a: users.get(a, {}).get("name") or users.get(a, {}).get("email") or a  # noqa: E731
        series: dict[str, dict] = {}
        for i in range(days):
            d = _day(now - (days - 1 - i) * 86_400_000)
            series[d] = {"day": d, "usd": 0.0, "calls": 0}
        tot = {"usd": 0.0, "calls": 0, "failed": 0, "in": 0, "out": 0, "cacheRead": 0, "cacheWrite": 0}
        per_user: dict[str, dict] = defaultdict(lambda: {"usd": 0.0, "calls": 0})
        by_route: dict[str, dict] = defaultdict(lambda: {"usd": 0.0, "calls": 0})
        by_feature: dict[str, dict] = defaultdict(lambda: {"usd": 0.0, "calls": 0})
        for e in self.events(now - days * 86_400_000):
            if e["kind"] != "ai":
                continue
            usd = float(e.get("usd") or 0)
            d = _day(e["t"])
            if d in series:
                series[d]["usd"] += usd
                series[d]["calls"] += 1
            if d != today:
                continue
            tot["calls"] += 1
            tot["failed"] += 0 if e.get("ok", True) else 1
            tot["usd"] += usd
            for k, f in (("in", "tin"), ("out", "tout"), ("cacheRead", "tcr"), ("cacheWrite", "tcw")):
                tot[k] += int(e.get(f) or 0)
            for bucket, key in ((per_user, e.get("acct") or "unknown"), (by_route, e.get("route") or "unknown"), (by_feature, e.get("feature") or "other")):
                bucket[key]["usd"] += usd
                bucket[key]["calls"] += 1
        prompt = tot["in"] + tot["cacheRead"] + tot["cacheWrite"]
        rows = lambda b: sorted(({"key": k, **v} for k, v in b.items()), key=lambda r: (-r["usd"], -r["calls"]))  # noqa: E731
        return {
            "day": today,
            "today": {**tot, "cacheShare": (tot["cacheRead"] / prompt) if prompt else 0.0},
            "users": [{"acct": r["key"], "who": name(r["key"]), "usd": r["usd"], "calls": r["calls"]} for r in rows(per_user)[:100]],
            "spentByUser": {k: v["usd"] for k, v in per_user.items()},
            "routes": rows(by_route), "features": rows(by_feature),
            "series": list(series.values()),
            "settings": self.state()["ai"],
        }

    # -------------------------------------------------------------- owner actions
    # -------------------------------------------------------------- reservations
    def reserve(self, acct: str, plan: str | None, name: str | None = None, email: str | None = None) -> dict | None:
        """A signed-in person reserves a paid plan (or cancels with None). One per person; the latest choice wins.
        Kept in its own document, not as events, so a reservation never ages out."""
        if plan is not None and plan not in PLANS:
            raise EngineError("Unknown plan.", 400, "bad_plan")
        now = int(time.time() * 1000)

        def change(doc: dict) -> None:
            if plan is None:
                doc.pop(acct, None)
                return
            prev = doc.get(acct) or {}
            doc[acct] = {"plan": plan, "at": prev["at"] if prev.get("plan") == plan else now, "first": prev.get("first", now),
                         **{k: str(v)[:200] for k, v in (("name", name), ("email", email)) if v}}

        return self.update("reservations.json", change).get(acct)

    def reservations(self, acct: str | None = None, days: int = 30) -> dict:
        """Who reserved which plan, newest first, how many per plan and per day, and what they would pay a month."""
        doc, _ = self._doc("reservations.json", {})
        users = self.users()
        rows = sorted(({"acct": a, "plan": r["plan"], "at": r.get("at"), "first": r.get("first"),
                        "name": r.get("name") or users.get(a, {}).get("name"), "email": r.get("email") or users.get(a, {}).get("email"),
                        "country": users.get(a, {}).get("country")}
                       for a, r in doc.items() if isinstance(r, dict) and r.get("plan") in PLANS), key=lambda r: -(r["at"] or 0))
        now = time.time() * 1000
        per_day = Counter(_day(r["at"]) for r in rows if r["at"] and r["at"] >= now - days * 86_400_000)
        series = [{"day": d, "reserved": per_day.get(d, 0)} for d in (_day(now - i * 86_400_000) for i in range(days - 1, -1, -1))]
        plans = {p: sum(1 for r in rows if r["plan"] == p) for p in PLANS}
        return {"total": len(rows), "plans": plans, "prices": PLANS, "monthlyUsd": sum(PLANS[r["plan"]] for r in rows),
                "series": series, "rows": rows[:500], "mine": (doc.get(acct) or None) if acct else None}

    # -------------------------------------------------------------- usage limits (see usage.py)
    def usage_policy(self) -> dict:
        return clean_policy(self._doc("state.json", {})[0].get("usage"))

    def usage_sync(self, deltas: list[dict]) -> dict:
        """Adds what a studio server counted and returns the merged record for everyone."""
        now = time.time() * 1000
        clean: list[tuple[str, str, float, float, float]] = []
        for d in deltas[:20_000]:
            if not isinstance(d, dict):
                continue
            k, m = str(d.get("k") or "")[:300], d.get("m")
            try:
                a, x, t = float(d.get("a") or 0), float(d.get("x") or 0), float(d.get("t") or now)
            except (TypeError, ValueError):
                continue
            if not k or k.startswith("__") or m not in METERS or not all(math.isfinite(v) for v in (a, x, t)) or abs(a) > 1e7:
                continue
            clean.append((k, m, a, max(0.0, x), min(t, now)))

        def change(doc: dict) -> None:
            glob = (doc.get("__all__") or {}).get("r")
            for k, m, a, x, t in clean:
                fresh = k not in doc
                e = entry_of(doc, k)
                if fresh and glob:
                    e["r"] = json.loads(json.dumps(glob))
                _apply_delta(e, m, a, x, t)
            # an entry with earned units (rw > 0) is kept until it is older than 180 days; the rest as before.
            # rw is a number when the studio wrote it; anything else (text, a bool, damage) counts as no earned units.
            def earned(v: dict) -> bool:
                rw = v.get("rw")
                return isinstance(rw, (int, float)) and not isinstance(rw, bool) and math.isfinite(rw) and rw > 0

            for k in [k for k, v in doc.items() if not k.startswith("__") and (v.get("seen") or 0) < now - 8 * 86_400_000
                      and not any((v.get("x") or {}).values())
                      and not (earned(v) and (v.get("seen") or 0) >= now - REWARD_KEEP_MS)]:
                doc.pop(k, None)

        doc = self.update("usage.json", change) if clean else self._doc("usage.json", {})[0]
        return {"ledger": doc, "at": now}

    def _usage_row(self, key: str, policy: dict, ledger: dict, users: dict, accts: list[str], now: float) -> dict:
        tier, lim, rule = effective(policy, key, now=now)
        mv = meters_view(ledger.get(key), lim, now)
        u = next((users[a] for a in accts if a in users), {})
        return {"key": key, "acct": accts[0], "accts": accts, "name": u.get("name"), "email": u.get("email"), "tier": tier,
                "base": base_tier(key), "rule": rule, "limits": lim, "meters": mv,
                "top": max(mv[m][w]["pct"] for m in METERS for w in WINDOWS), "last": (ledger.get(key) or {}).get("seen")}

    def usage_view(self, q: str = "", limit: int = 200) -> dict:
        """Everyone's usage against their plan, fullest first, and the owner's policy."""
        now = time.time() * 1000
        policy, users = self.usage_policy(), self.users()
        ledger = self._doc("usage.json", {})[0]
        by_key: dict[str, list[str]] = defaultdict(list)
        for a in users:
            by_key[usage_key(a)].append(a)
        keys = {k for k in ledger if not k.startswith(("__", "g-", "f-"))} | set(policy["people"])
        rows = [self._usage_row(k, policy, ledger, users, by_key.get(k) or [k], now) for k in keys]
        ql = q.strip().lower()
        if ql:
            rows = [r for r in rows if ql in " ".join(str(v) for v in (r["key"], r["name"], r["email"], r["tier"]) if v).lower()]
        rows.sort(key=lambda r: (-r["top"], -(r["last"] or 0)))
        shared = []
        for k, e in ledger.items():
            if not k.startswith(("g-", "f-")):
                continue
            tier = "guest" if k.startswith("g-") else "free"
            factor = policy["guestNetworkFactor"] if k.startswith("g-net:") else policy["networkFactor"] if k.startswith("f-net:") else policy["deviceFactor"]
            lim = {f: v * factor for f, v in policy["tiers"][tier].items()}
            mv = meters_view(e, lim, now)
            top = max(mv[m][w]["pct"] for m in METERS for w in WINDOWS)
            if top >= 50:
                shared.append({"key": k, "kind": "network" if "-net:" in k else "device", "tier": tier, "factor": factor, "meters": mv, "top": top})
        shared.sort(key=lambda r: -r["top"])
        return {"policy": policy, "rows": rows[:limit], "total": len(rows), "near": sum(1 for r in rows if 80 <= r["top"] < 100),
                "atLimit": sum(1 for r in rows if r["top"] >= 100), "shared": shared[:30],
                "globalReset": (ledger.get("__all__") or {}).get("at")}

    def usage_person(self, acct: str) -> dict:
        now = time.time() * 1000
        key = usage_key(acct)
        users = self.users()
        accts = sorted({a for a in users if usage_key(a) == key} | {acct}, key=lambda a: a != acct)
        return self._usage_row(key, self.usage_policy(), self._doc("usage.json", {})[0], users, accts, now)

    def usage_set_policy(self, actor: str, body: dict) -> dict:
        """The plans' numbers, the unit weights and the shared ceilings (people's own rules are kept)."""
        now = time.time() * 1000

        def change(doc: dict) -> None:
            old = clean_policy(doc.get("usage"))
            merged = {**old, **{k: v for k, v in body.items() if k in ("tiers", "units", "aiCallUsd", "deviceFactor", "networkFactor", "guestNetworkFactor", "ownKeyFactor", "ownKeyTiers")}}
            if isinstance(body.get("tiers"), dict):
                merged["tiers"] = {t: {**old["tiers"][t], **(body["tiers"].get(t) or {})} for t in old["tiers"]}
            if isinstance(body.get("units"), dict):
                merged["units"] = {**old["units"], **body["units"]}
            merged["people"] = old["people"]
            doc["usage"] = {**clean_policy(merged), "at": now, "by": actor}

        doc = self.update("state.json", change)
        self.add([{"kind": "owner", "t": now, "actor": actor, "action": "usage_policy", "target": "plans",
                   "reason": "; ".join(f"{k} changed" for k in body if k in ("tiers", "units", "aiCallUsd", "deviceFactor", "networkFactor", "guestNetworkFactor", "ownKeyFactor", "ownKeyTiers"))[:300]}])
        return clean_policy(doc.get("usage"))

    def usage_act(self, actor: str, acct: str, body: dict) -> dict:
        """The owner's change for one person: plan, multiplier, own numbers, until; reset; extra usage.
        Each change leaves the person a notice (with the owner's message, if any)."""
        now = time.time() * 1000
        key = usage_key(acct)
        notes: list[dict] = []
        did: list[str] = []
        if any(f in body for f in ("tier", "scale", "limits", "until")):
            old = effective(self.usage_policy(), key, now=now)

            def change(doc: dict) -> None:
                pol = clean_policy(doc.get("usage"))
                rule = {k: v for k, v in (pol["people"].get(key) or {}).items() if k not in ("at", "by")}
                for f in ("tier", "scale", "limits", "until"):
                    if f in body:
                        if body[f] in (None, "", {}, 1) and not (f == "limits" and body[f]):
                            rule.pop(f, None)
                        else:
                            rule[f] = body[f]
                r = clean_rule(rule)
                if r:
                    pol["people"][key] = {**r, "at": now, "by": actor}
                else:
                    pol["people"].pop(key, None)
                doc["usage"] = {**pol, **{k: v for k, v in (doc.get("usage") or {}).items() if k in ("at", "by")}}

            doc = self.update("state.json", change)
            new = effective(clean_policy(doc.get("usage")), key, now=now)
            msg = describe_change((old[0], old[1]), (new[0], new[1]), (new[2] or {}).get("until"))
            if msg:
                notes.append(notice("limits", *msg, now))
            did.append(f"plan {new[0]}" + (f" ×{new[2]['scale']}" if new[2] and new[2].get("scale") else "") + (" own limits" if new[2] and new[2].get("limits") else ""))
        rs = body.get("reset")
        if isinstance(rs, dict):
            meters = [m for m in (rs.get("meters") or list(METERS)) if m in METERS]
            windows = [w for w in (rs.get("windows") or list(WINDOWS)) if w in WINDOWS]
            if meters and windows:
                self.update("usage.json", lambda d: reset(entry_of(d, key), meters, windows, now))
                notes.append(notice("reset", *describe_reset(meters, windows), now))
                did.append(f"reset {'+'.join(meters)} {'+'.join(windows)}")
        ex = body.get("extra")
        if isinstance(ex, dict):
            tier, lim, _ = effective(self.usage_policy(), key, now=now)
            free = self.usage_policy()["tiers"]["free"]
            give: dict[str, float] = {}
            for m in METERS:
                try:
                    n = float(ex.get(m) or 0)
                except (TypeError, ValueError):
                    n = 0
                if 0 < n <= 100 and lim is not None:
                    give[m] = n
            if give:
                def add(d: dict) -> None:
                    e = entry_of(d, key)
                    for m, n in give.items():
                        per = (lim or {}).get(METER_FIELDS[m]["s"]) or free[METER_FIELDS[m]["s"]]
                        e["x"][m] = round((e["x"].get(m) or 0) + n * per, 6)
                    e["seen"] = max(e.get("seen") or 0, now)
                self.update("usage.json", add)
                notes.append(notice("extra", *describe_extra(give), now))
                did.append("extra " + ", ".join(f"{m} {n:g}" for m, n in give.items()))
        message = str(body.get("message") or "").strip()[:400]
        if message:
            if notes:
                notes[0]["body"] = f"{notes[0]['body']} {message}"[:600]
            else:
                notes.append(notice("message", "A message from the studio", message, now))
        self._notify(acct, notes)
        if did or message:
            self.add([{"kind": "owner", "t": now, "actor": actor, "action": "usage", "target": acct, "reason": "; ".join(did)[:300] or "message"}])
        return self.usage_person(acct)

    def usage_reset_all(self, actor: str, meters: list[str], windows: list[str], message: str = "") -> dict:
        """Everyone's windows start again (after an outage, say); everyone gets a notice."""
        now = time.time() * 1000
        meters = [m for m in meters if m in METERS] or list(METERS)
        windows = [w for w in windows if w in WINDOWS] or list(WINDOWS)

        def change(d: dict) -> None:
            for k in [k for k in d if not k.startswith("__")]:
                reset(entry_of(d, k), meters, windows, now)
            glob = d.setdefault("__all__", {"r": {m: {"s": 0, "w": 0} for m in METERS}})
            for m in meters:
                for w in windows:
                    glob["r"].setdefault(m, {})[w] = now
            glob["at"] = now

        self.update("usage.json", change)
        title, body = describe_reset(meters, windows)
        n = notice("reset", title.replace("usage reset", "usage reset for everyone"), f"{body} {message.strip()[:400]}".strip(), now)
        self._notify("__all__", [n])
        self.add([{"kind": "owner", "t": now, "actor": actor, "action": "usage_reset_all", "target": "everyone",
                   "reason": f"reset {'+'.join(meters)} {'+'.join(windows)}"}])
        return {"ok": True, "at": now}

    # -------------------------------------------------------------- notices people get in the studio
    def _notify(self, acct: str, items: list[dict]) -> None:
        if not items:
            return

        def change(doc: dict) -> None:
            doc[acct] = (list(doc.get(acct) or []) + items)[-_MAX_NOTICES:]

        self.update("notices.json", change)

    def notices(self, acct: str) -> dict:
        doc = self._doc("notices.json", {})[0]
        seen = (doc.get("__seen__") or {}).get(acct, 0)
        first = (self.users().get(acct) or {}).get("first") or 0
        mine = [dict(n) for n in doc.get(acct) or []]
        everyone = [{**n, "read": n["t"] <= seen} for n in doc.get("__all__") or [] if n["t"] >= first - 60_000]
        out = sorted(mine + everyone, key=lambda n: -n["t"])[:_MAX_NOTICES]
        return {"notices": out, "unread": sum(1 for n in out if not n["read"])}

    def notices_read(self, acct: str, ids: list[str] | None = None) -> dict:
        now = time.time() * 1000
        want = set(ids or [])

        def change(doc: dict) -> None:
            for n in doc.get(acct) or []:
                if ids is None or n["id"] in want:
                    n["read"] = True
            seen = doc.setdefault("__seen__", {})
            if ids is None:
                seen[acct] = now
            else:
                ts = [n["t"] for n in doc.get("__all__") or [] if n["id"] in want]
                if ts:
                    seen[acct] = max(seen.get(acct, 0), max(ts))

        self.update("notices.json", change)
        return self.notices(acct)

    def act(self, actor: str, action: str, target: str, **fields: Any) -> dict:
        now = time.time() * 1000

        def change(doc: dict) -> None:
            for k in ("suspended", "notes", "issues", "dismissed"):
                doc.setdefault(k, {})
            if action == "suspend":
                doc["suspended"][target] = {"by": actor, "at": now, "reason": fields.get("reason") or "", "scope": fields.get("scope") or "all"}
            elif action == "unsuspend":
                doc["suspended"].pop(target, None)
            elif action == "note":
                doc["notes"][target] = fields.get("text") or ""
            elif action == "issue":
                doc["issues"][target] = {"status": fields.get("status") or "new", "at": now, "by": actor}
            elif action == "dismiss":
                doc["dismissed"][target] = now
            elif action == "announce":
                doc["announcement"] = {"text": (fields.get("text") or "")[:500], "on": bool(fields.get("on")), "at": now}
            elif action == "ai":
                old, new = ai_settings(doc.get("ai")), dict(fields.get("settings") or {})
                # Per-person limits are merged one by one; a person set to null loses their own limit.
                if isinstance(new.get("users"), dict):
                    new["users"] = {k: v for k, v in {**old["users"], **new["users"]}.items() if v is not None}
                doc["ai"] = {**ai_settings({**old, **new}), "at": now, "by": actor}
            else:
                raise EngineError("Unknown owner action.", 400, "bad_action")

        doc = self.update("state.json", change)
        if action != "note":
            self.add([{"kind": "owner", "t": now, "actor": actor, "action": action, "target": target,
                       "reason": fields.get("reason") or (_ai_change(fields.get("settings")) if action == "ai" else None),
                       "status": fields.get("status"), "scope": fields.get("scope")}])
        return doc


def _money(v: Any) -> float | None:
    """A daily limit in dollars: a number from 0 to 10,000, or None for no limit."""
    if v is None or v == "":
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(min(max(f, 0.0), 10_000.0), 4) if f == f else None


def ai_settings(raw: Any) -> dict:
    """The owner's AI settings, cleaned: route order, Claude model and thinking, daily limits."""
    raw = raw if isinstance(raw, dict) else {}
    routes = [r for r in raw.get("routes", AI_DEFAULTS["routes"]) if r in AI_ROUTES] if isinstance(raw.get("routes", []), list) else []
    routes = list(dict.fromkeys(routes))
    model = str(raw.get("model") or AI_DEFAULTS["model"])[:60]
    effort = raw.get("effort") if raw.get("effort") in ("low", "medium", "high") else AI_DEFAULTS["effort"]
    users = raw.get("users") if isinstance(raw.get("users"), dict) else {}
    out = {"routes": routes, "model": model if re.fullmatch(r"[a-z0-9.-]+", model) else AI_DEFAULTS["model"], "effort": effort,
           "dailyUsd": _money(raw.get("dailyUsd")), "userDailyUsd": _money(raw.get("userDailyUsd")),
           "users": {str(k)[:200]: _money(v) for k, v in list(users.items())[:2000] if _money(v) is not None}}
    for k in ("at", "by"):
        if raw.get(k) is not None:
            out[k] = raw[k]
    return out


def _ai_change(settings: Any) -> str:
    """The owner log's one line for an AI settings change."""
    if not isinstance(settings, dict):
        return "AI settings"
    return "; ".join(f"{k} = {json.dumps(v)[:80]}" for k, v in settings.items())[:300]


# ------------------------------------------------------------------ errors the engine itself hits
_store: OwnerStore | None = None


def bind(base) -> OwnerStore:
    global _store
    _store = OwnerStore(base)
    _store.base = base
    return _store


def store() -> OwnerStore | None:
    """The owner store on the engine's current root storage (rebound if the engine was reconfigured)."""
    try:
        from .api import engine
    except Exception:  # noqa: BLE001
        return _store
    if _store is None or getattr(_store, "base", None) is not engine.base:
        return bind(engine.base)
    return _store


def record_engine_error(message: str, *, path: str | None = None, tenant: str | None = None, exc: BaseException | None = None,
                        version: str | None = None) -> None:
    """Keeps an unexpected engine failure (with its stack) for the owner. Never raises."""
    st = store()
    if st is None:
        return
    try:
        stack = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)) if exc else None
        st.add([{"kind": "error", "service": "engine", "level": "error", "message": message, "stack": stack, "path": path,
                     "ws": tenant, "acct": tenant, "version": version, "t": time.time() * 1000}])
    except Exception:  # noqa: BLE001
        log.exception("could not record an engine error for the owner")


# ------------------------------------------------------------------ API
router = APIRouter(prefix="/v2/owner", tags=["owner"])


def _check(request: Request) -> str:
    want = owner_key(os.environ.get("ENGINE_TOKEN"))
    sent = request.headers.get("x-owner-key", "")
    if not os.environ.get("ENGINE_TOKEN") and not os.environ.get("ENGINE_OWNER_OPEN"):
        raise EngineError("The owner area needs ENGINE_TOKEN to be set.", 403, "forbidden")
    import hmac
    if not hmac.compare_digest(sent.encode(), want.encode()):
        raise EngineError("Owners only.", 403, "forbidden")
    return (request.headers.get("x-engine-user") or "owner")[:200]


def _s() -> OwnerStore:
    st = store()
    if st is None:
        raise EngineError("The owner store isn't ready.", 503, "unavailable")
    return st


class EventsIn(BaseModel):
    events: list[dict] = Field(default_factory=list)


class ActionIn(BaseModel):
    action: str
    target: str = ""
    reason: str | None = None
    scope: str | None = None
    status: str | None = None
    text: str | None = None
    on: bool | None = None
    settings: dict | None = None


@router.post("/events")
def post_events(body: EventsIn, request: Request) -> dict:
    _check(request)
    return {"stored": _s().add(body.events)}


@router.get("/overview")
def get_overview(request: Request, days: int = 30) -> dict:
    _check(request)
    return _s().overview(max(1, min(days, 365)))


@router.get("/users")
def get_users(request: Request, q: str = "", limit: int = 100, offset: int = 0, sort: str = "last") -> dict:
    _check(request)
    return _s().user_list(q, max(1, min(limit, 500)), max(0, offset), sort)


@router.get("/users/{acct:path}")
def get_user(acct: str, request: Request) -> dict:
    _check(request)
    return _s().user_detail(acct)


@router.get("/issues")
def get_issues(request: Request, days: int = 7, status: str = "open") -> dict:
    _check(request)
    return _s().issues(max(1, min(days, 90)), status)


@router.get("/log")
def get_log(request: Request, limit: int = 200, service: str = "", level: str = "", kinds: str = "error,limit,owner,use") -> dict:
    _check(request)
    return _s().log(max(1, min(limit, 1000)), service, level, kinds)


@router.get("/flags")
def get_flags(request: Request) -> dict:
    _check(request)
    return _s().flags()


@router.get("/state")
def get_state(request: Request) -> dict:
    """Suspensions and the announcement (the studio caches this to enforce suspensions)."""
    _check(request)
    st = _s().state()
    return {"suspended": st["suspended"], "announcement": st["announcement"], "ai": st["ai"], "usage": st["usage"]}


@router.get("/ai")
def get_ai(request: Request, days: int = 14) -> dict:
    """AI spending: today's total and per person (the studio enforces the daily limits from this), by route, feature and day."""
    _check(request)
    return _s().ai(max(1, min(days, 90)))


class ReserveIn(BaseModel):
    acct: str = Field(min_length=1, max_length=300)
    plan: str | None = None
    name: str | None = None
    email: str | None = None


@router.get("/reservations")
def get_reservations(request: Request, acct: str = "", days: int = 30) -> dict:
    """Plan reservations (the owner's Sales page), and with ?acct= that person's own reservation."""
    _check(request)
    return _s().reservations(acct or None, max(1, min(days, 365)))


@router.post("/reservations")
def post_reservation(body: ReserveIn, request: Request) -> dict:
    """The studio records a signed-in person's reservation (plan) or its cancellation (plan: null)."""
    _check(request)
    return {"reservation": _s().reserve(body.acct, body.plan, body.name, body.email)}


@router.get("/audit")
def get_audit(request: Request, limit: int = 100) -> dict:
    _check(request)
    now = time.time() * 1000
    evs = [e for e in _s().events(now - 90 * 86_400_000) if e["kind"] == "owner"]
    return {"audit": evs[::-1][:limit]}


@router.post("/actions")
def post_action(body: ActionIn, request: Request) -> dict:
    actor = _check(request)
    doc = _s().act(actor, body.action, body.target, reason=body.reason, scope=body.scope, status=body.status, text=body.text, on=body.on,
                   settings=body.settings)
    return {"ok": True, "suspended": doc.get("suspended", {}), "announcement": doc.get("announcement"), "ai": ai_settings(doc.get("ai"))}


# ------------------------------------------------------------------ usage limits and notices
class SyncIn(BaseModel):
    deltas: list[dict] = Field(default_factory=list)


class UsagePersonIn(BaseModel):
    acct: str = Field(min_length=1, max_length=300)
    tier: str | None = None
    scale: float | None = None
    limits: dict | None = None
    until: float | None = None
    reset: dict | None = None
    extra: dict | None = None
    message: str | None = None


class ResetAllIn(BaseModel):
    meters: list[str] = Field(default_factory=lambda: list(METERS))
    windows: list[str] = Field(default_factory=lambda: list(WINDOWS))
    message: str = ""


class NoticesReadIn(BaseModel):
    acct: str = Field(min_length=1, max_length=300)
    ids: list[str] | None = None


@router.get("/usage")
def get_usage(request: Request, q: str = "", limit: int = 200) -> dict:
    """Everyone's usage against their plan (fullest first) and the plans' numbers."""
    _check(request)
    return _s().usage_view(q, max(1, min(limit, 1000)))


@router.get("/usage/person")
def get_usage_person(request: Request, acct: str) -> dict:
    _check(request)
    return _s().usage_person(acct)


@router.post("/usage/policy")
def post_usage_policy(body: dict, request: Request) -> dict:
    actor = _check(request)
    return {"policy": _s().usage_set_policy(actor, body if isinstance(body, dict) else {})}


@router.post("/usage/person")
def post_usage_person(body: UsagePersonIn, request: Request) -> dict:
    actor = _check(request)
    return {"person": _s().usage_act(actor, body.acct, body.model_dump(exclude_unset=True, exclude={"acct"}))}


@router.post("/usage/reset-all")
def post_usage_reset_all(body: ResetAllIn, request: Request) -> dict:
    actor = _check(request)
    return _s().usage_reset_all(actor, body.meters, body.windows, body.message)


@router.post("/usage/sync")
def post_usage_sync(body: SyncIn, request: Request) -> dict:
    """The studio's server sends what it counted and gets the merged record (every server's)."""
    _check(request)
    return _s().usage_sync(body.deltas)


@router.get("/notices")
def get_notices(request: Request, acct: str) -> dict:
    _check(request)
    return _s().notices(acct[:300])


@router.post("/notices/read")
def post_notices_read(body: NoticesReadIn, request: Request) -> dict:
    _check(request)
    return _s().notices_read(body.acct, body.ids)


def iter_jsonl(lines: Iterable[str]) -> list[dict]:  # small helper for tests
    return [json.loads(x) for x in lines if x.strip()]
