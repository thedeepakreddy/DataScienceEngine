"""Usage limits per plan, like Claude's: two meters (AI and Studio), each with a 5-hour window
that starts at a person's first use and a weekly window. Whichever runs out first stops them.

- **AI** is counted in US dollars the studio pays (Claude's real cost per call; ARC and Gemini at a
  small fixed cost per call the owner sets). People never see dollars, only how much is used.
- **Studio** is counted in work units: an analysis or SQL query 1, a forecast 3, model training 5,
  AutoML 10, notebook code 2 a minute, an upload 1 per 10 MB (the owner can change the weights).

The plans (guest, free, pro, team) and every number are the owner's to change, and so is each
person's own rule: another plan, a multiplier, their own numbers, until a date. The owner can also
reset a person's windows, give them extra usage, or reset everyone. Each of those leaves the person
a notice in the studio.

The studio's server counts and enforces (it knows who is asking, before any work starts); this
module keeps the shared record. The studio sends what it counted as small additions ("deltas")
every few seconds and gets the merged record back, so several servers agree. Kept free of I/O so
it can be tested on its own; owner.py stores the documents.
"""

from __future__ import annotations

import math
import re
import time
import uuid
from typing import Any

SESSION_MS = 5 * 3_600_000
WEEK_MS = 7 * 86_400_000
WINDOWS = {"s": SESSION_MS, "w": WEEK_MS}
METERS = ("ai", "studio")
TIERS = ("guest", "free", "pro", "team")
ALL_TIERS = (*TIERS, "unlimited")
METER_FIELDS = {"ai": {"s": "ai5h", "w": "aiWeek"}, "studio": {"s": "studio5h", "w": "studioWeek"}}
LIMIT_FIELDS = ("ai5h", "aiWeek", "studio5h", "studioWeek", "notebooks", "uploadMb", "schedules")
TIER_NAMES = {"guest": "Guest", "free": "Free", "pro": "Pro", "team": "Team", "unlimited": "Unlimited"}

DEFAULT_TIERS: dict[str, dict[str, float]] = {
    "guest": {"ai5h": 0, "aiWeek": 0, "studio5h": 15, "studioWeek": 30, "notebooks": 0, "uploadMb": 10, "schedules": 0},
    "free": {"ai5h": 0.10, "aiWeek": 0.50, "studio5h": 100, "studioWeek": 400, "notebooks": 2, "uploadMb": 100, "schedules": 0},
    "pro": {"ai5h": 1.20, "aiWeek": 5.00, "studio5h": 800, "studioWeek": 4000, "notebooks": 6, "uploadMb": 1000, "schedules": 10},
    "team": {"ai5h": 2.00, "aiWeek": 8.00, "studio5h": 1200, "studioWeek": 6000, "notebooks": 10, "uploadMb": 2000, "schedules": 20},
}
DEFAULT_UNITS: dict[str, float] = {
    "analysis": 1, "sql": 1, "forecast": 3, "text": 3, "train": 5, "automl": 10, "pipeline": 5,
    "predict": 0.2, "notebookMinute": 2, "upload10Mb": 1,
}
DEFAULT_POLICY: dict[str, Any] = {
    "tiers": DEFAULT_TIERS, "units": DEFAULT_UNITS,
    # A studio-paid ARC or Gemini call, in dollars (Claude reports its real cost).
    "aiCallUsd": 0.002,
    # Free and guest use on one device, all accounts together: at most this many allowances.
    "deviceFactor": 2,
    # Free accounts on one network (an office, a home): at most this many allowances together.
    "networkFactor": 10,
    # Guests on one network: clearing cookies or a private window doesn't start over.
    "guestNetworkFactor": 4,
    # A person's own ARC key: their AI calls count this many times less (10: ten times the usage).
    "ownKeyFactor": 10,
    # The plans that may add their own ARC key (an unlimited rule and owners always may).
    "ownKeyTiers": ["pro", "team"],
    "people": {},
}
DISPOSABLE = {"mailinator.com", "guerrillamail.com", "10minutemail.com", "tempmail.com", "temp-mail.org", "yopmail.com", "trashmail.com",
              "sharklasers.com", "getnada.com", "dispostable.com", "maildrop.cc", "throwawaymail.com", "fakeinbox.com", "mintemail.com"}
MAX_NOTICES = 40
KEEP_MS = WEEK_MS + 86_400_000


def _num(v: Any, lo: float, hi: float) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else min(max(f, lo), hi)


def clean_limits(raw: Any, base: dict[str, float] | None = None, partial: bool = False) -> dict[str, float]:
    """Plan numbers, each clipped to a sane range; missing ones from `base` (or left out with partial)."""
    raw = raw if isinstance(raw, dict) else {}
    out: dict[str, float] = {}
    for f in LIMIT_FIELDS:
        hi = 100_000.0 if f.startswith("ai") else 10_000_000.0
        v = _num(raw.get(f), 0.0, hi)
        if v is not None:
            out[f] = round(v, 4) if f.startswith("ai") else round(v, 2)
        elif not partial and base is not None:
            out[f] = base[f]
    return out


def clean_rule(raw: Any) -> dict | None:
    """A person's own rule: another plan, a multiplier, their own numbers, until when."""
    if not isinstance(raw, dict):
        return None
    out: dict[str, Any] = {}
    if raw.get("tier") in ALL_TIERS:
        out["tier"] = raw["tier"]
    scale = _num(raw.get("scale"), 0.0, 1000.0)
    if scale is not None and scale != 1:
        out["scale"] = round(scale, 3)
    limits = clean_limits(raw.get("limits"), partial=True)
    if limits:
        out["limits"] = limits
    until = _num(raw.get("until"), 0, 4e12)
    if until:
        out["until"] = int(until)
    if not out:
        return None
    for k in ("at", "by"):
        if raw.get(k) is not None:
            out[k] = raw[k]
    return out


def clean_policy(raw: Any) -> dict:
    """The owner's usage policy, with anything missing or odd replaced by the defaults."""
    raw = raw if isinstance(raw, dict) else {}
    tiers_in = raw.get("tiers") if isinstance(raw.get("tiers"), dict) else {}
    units_in = raw.get("units") if isinstance(raw.get("units"), dict) else {}
    people_in = raw.get("people") if isinstance(raw.get("people"), dict) else {}
    out = {
        "tiers": {t: clean_limits(tiers_in.get(t), DEFAULT_TIERS[t]) for t in TIERS},
        "units": {k: (lambda v, d: d if v is None else v)(_num(units_in.get(k), 0.0, 10_000.0), d) for k, d in DEFAULT_UNITS.items()},
        "aiCallUsd": (lambda v: DEFAULT_POLICY["aiCallUsd"] if v is None else v)(_num(raw.get("aiCallUsd"), 0.0, 10.0)),
        "people": {},
    }
    for k in ("deviceFactor", "networkFactor", "guestNetworkFactor", "ownKeyFactor"):
        v = _num(raw.get(k), 1.0, 1000.0)
        out[k] = DEFAULT_POLICY[k] if v is None else v
    own = raw.get("ownKeyTiers")
    out["ownKeyTiers"] = [t for t in TIERS if t != "guest" and t in own] if isinstance(own, list) else list(DEFAULT_POLICY["ownKeyTiers"])
    for key, rule in list(people_in.items())[:5000]:
        r = clean_rule(rule)
        if r:
            out["people"][str(key)[:300]] = r
    for k in ("at", "by"):
        if raw.get(k) is not None:
            out[k] = raw[k]
    return out


def usage_key(acct: str) -> str:
    """One person, however their address is written: Gmail ignores dots and anything after +, and
    other providers ignore the +tag, so john.smith+2@gmail.com and johnsmith@gmail.com are one."""
    a = str(acct or "").strip()[:300]
    if not a.startswith("email:"):
        return a
    local, _, dom = a[6:].lower().partition("@")
    local = local.split("+", 1)[0]
    if dom in ("gmail.com", "googlemail.com"):
        local, dom = local.replace(".", ""), "gmail.com"
    return f"email:{local}@{dom}"


def base_tier(key: str) -> str:
    """The plan someone has without the owner's rule: guests and throwaway addresses get Guest."""
    if key.startswith("anon-") or not key:
        return "guest"
    m = re.match(r"email:[^@]*@(.+)$", key)
    if m and m.group(1) in DISPOSABLE:
        return "guest"
    return "free"


def effective(policy: dict, key: str, base: str | None = None, now: float | None = None) -> tuple[str, dict | None, dict | None]:
    """(plan, limits or None for unlimited, the rule in force) for a person."""
    now = time.time() * 1000 if now is None else now
    rule = policy["people"].get(key)
    if rule and rule.get("until") and rule["until"] <= now:
        rule = None
    tier = (rule or {}).get("tier") or base or base_tier(key)
    if tier == "unlimited":
        return tier, None, rule
    lim = dict(policy["tiers"].get(tier) or policy["tiers"]["free"])
    if rule:
        scale = rule.get("scale")
        if scale:
            for f in ("ai5h", "aiWeek", "studio5h", "studioWeek"):
                lim[f] = lim[f] * scale
        lim.update(rule.get("limits") or {})
    return tier, lim, rule


# ------------------------------------------------------------------ the record (ledger)
def new_entry() -> dict:
    return {"ai": {"s": None, "w": None}, "studio": {"s": None, "w": None}, "x": {"ai": 0.0, "studio": 0.0},
            "r": {"ai": {"s": 0, "w": 0}, "studio": {"s": 0, "w": 0}}, "seen": 0}


def entry_of(ledger: dict, key: str) -> dict:
    e = ledger.get(key)
    if not isinstance(e, dict):
        e = ledger[key] = new_entry()
    base = new_entry()
    for k, v in base.items():
        e.setdefault(k, v)
    return e


def apply_delta(e: dict, meter: str, amount: float, extra: float, t: float) -> None:
    """Adds `amount` to both windows of `meter` at time t (a window that ended starts again at t),
    and takes `extra` from the person's extra usage. Counting from before a reset is ignored."""
    if meter not in METERS:
        return
    for win, dur in WINDOWS.items():
        if t < (e["r"][meter].get(win) or 0):
            continue
        w = e[meter].get(win)
        if w is None or t >= w[0] + dur:
            if amount > 0:
                e[meter][win] = [t, round(amount, 6)]
        else:
            w[1] = round(max(0.0, w[1] + amount), 6)
    if extra:
        e["x"][meter] = round(max(0.0, (e["x"].get(meter) or 0) - extra), 6)
    e["seen"] = max(e.get("seen") or 0, t)


def used(e: dict | None, meter: str, win: str, now: float) -> tuple[float, float | None]:
    """(used, when it resets) for one window; nothing used and no reset when the window ended."""
    w = (e or {}).get(meter, {}).get(win) if e else None
    if not w or now >= w[0] + WINDOWS[win]:
        return 0.0, None
    return w[1], w[0] + WINDOWS[win]


def reset(e: dict, meters: list[str], windows: list[str], now: float) -> None:
    for m in meters:
        if m not in METERS:
            continue
        for win in windows:
            if win in WINDOWS:
                e[m][win] = None
                e["r"][m][win] = now


def prune(ledger: dict, now: float) -> None:
    """Forgets people with no use for over a week and no extra usage left."""
    for k in [k for k, e in ledger.items() if (e.get("seen") or 0) < now - KEEP_MS and not any((e.get("x") or {}).values())]:
        ledger.pop(k, None)


def meters_view(e: dict | None, limits: dict | None, now: float, exact: bool = True) -> dict:
    """How much of each window is used: percent, when it resets, and (for the owner) the amounts."""
    out: dict[str, Any] = {}
    for m in METERS:
        out[m] = {}
        for win in WINDOWS:
            u, at = used(e, m, win, now)
            lim = None if limits is None else limits[METER_FIELDS[m][win]]
            pct = 0 if lim is None else (100 if lim <= 0 else min(100, math.floor(u / lim * 100 + 1e-9)))
            row: dict[str, Any] = {"pct": pct, "resetsAt": at}
            if exact:
                row.update(used=round(u, 4), limit=lim)
            out[m][win] = row
        out[m]["extra"] = round(((e or {}).get("x") or {}).get(m) or 0, 4) if exact else None
    return out


# ------------------------------------------------------------------ notices
def notice(kind: str, title: str, body: str, now: float | None = None) -> dict:
    return {"id": uuid.uuid4().hex[:12], "t": int(time.time() * 1000 if now is None else now), "kind": kind,
            "title": title[:120], "body": body[:600], "read": False}


def _amount(meter: str, v: float) -> str:
    return f"${v:,.2f}" if meter == "ai" else f"{v:,.0f}"


def describe_change(old: tuple[str, dict | None], new: tuple[str, dict | None], until: float | None) -> tuple[str, str] | None:
    """The notice for a changed plan or limits, in plain words (None when nothing changed for them)."""
    (ot, ol), (nt, nl) = old, new
    if ot == nt and ol == nl:
        return None
    when = f" until {time.strftime('%d %b %Y', time.gmtime(until / 1000))}" if until else ""
    if ot != nt:
        if nt == "unlimited":
            return "Your usage is now unlimited", f"You can use the studio and its AI without limits{when}."
        return f"Your plan is now {TIER_NAMES[nt]}", f"Your usage limits are now {TIER_NAMES[nt]}'s{when}."

    def total(lim: dict | None) -> float:
        if lim is None:
            return math.inf
        return sum(lim[f] / max(DEFAULT_TIERS["pro"][f], 1e-9) for f in ("ai5h", "aiWeek", "studio5h", "studioWeek"))

    up = total(nl) >= total(ol)
    return ("Your usage limits were raised" if up else "Your usage limits were lowered",
            ("You can do more with AI and the studio before you reach a limit" if up else "You'll reach your AI and studio limits sooner") + f"{when}.")


def describe_reset(meters: list[str], windows: list[str]) -> tuple[str, str]:
    what = " and ".join({"ai": "AI", "studio": "Studio"}[m] for m in meters if m in METERS) or "Your"
    which = "5-hour and weekly" if set(windows) >= {"s", "w"} else ("5-hour" if "s" in windows else "weekly")
    return f"{what} usage reset", f"Your {which} {what} usage starts again from zero. You can keep working now."


def describe_extra(extra: dict[str, float]) -> tuple[str, str]:
    parts = [f"{n:g} extra 5-hour {'allowance' if n == 1 else 'allowances'} of {'AI' if m == 'ai' else 'Studio'}" for m, n in extra.items() if n]
    return "You got extra usage", "You got " + " and ".join(parts) + ". It's used only after your plan's limit runs out."
