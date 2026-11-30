"""The workspace catalog: one shared record of a project, read and written by the
studio's steps, notebooks and agents alike.

- **Named datasets with immutable versions.** `sales` has versions 1, 2, 3…; each
  points at an engine dataset (content-addressed Parquet) and records who made it,
  from where, how (the operation, and its code when known) and which version it was
  built from. `head` is the current version; moving it is how undo works.
- **An activity log** of everything that happened (new versions, head moves,
  finished analyses, saved models), numbered by `seq`, so any screen can catch up
  with `changes(after=seq)` and wait for the next change.
- **No silent overwrites.** A write states the version it was based on; if the
  head has moved since, it is refused with `version_conflict` unless the caller
  explicitly forces it (which is logged).

The record is one JSON document per workspace, updated with compare-and-swap
(`Storage.put_if`), so it stays correct with several engine instances.
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from typing import Any

from .core import EngineError, now_iso

KEY = "catalog/state.json"
NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
SURFACES = {"studio", "notebook", "agent", "api", "schedule"}
LOG_KEEP = 2000           # activity entries kept in the record (older ones are summarised away)
VERSIONS_KEEP = 200       # versions kept per dataset (the head and the first are always kept)


def valid_name(name: str) -> str:
    if not NAME_RE.fullmatch(name or ""):
        raise EngineError("A dataset name starts with a letter or _, and has only letters, digits and _ (at most 64), "
                          "so it works as a SQL table and a Python or R name.", 422, "bad_name")
    return name


def empty_state() -> dict[str, Any]:
    return {"seq": 0, "datasets": {}, "log": []}


class Catalog:
    def __init__(self, storage) -> None:
        self.storage = storage
        self._changed = threading.Condition()
        self._cache: tuple[str, dict[str, Any]] | None = None  # (storage stamp, parsed record)

    # ---- reading ----
    def state(self) -> dict[str, Any]:
        """The record (read-only). Re-read only when storage says it changed, so frequent
        checks for news (the studio's live channel) cost a metadata lookup."""
        stamp = self.storage.stamp(KEY) if hasattr(self.storage, "stamp") else None
        if stamp is not None and self._cache and self._cache[0] == stamp:
            return self._cache[1]
        data, _ = self.storage.get_versioned(KEY)
        st = json.loads(data) if data else empty_state()
        if stamp is not None:
            self._cache = (stamp, st)
        return st

    def snapshot(self) -> dict[str, Any]:
        st = self.state()
        return {"seq": st["seq"], "datasets": [self._public(d) for d in sorted(st["datasets"].values(), key=lambda d: d["name"])]}

    def dataset(self, name: str) -> dict[str, Any]:
        d = self.state()["datasets"].get(valid_name(name))
        if not d:
            raise EngineError(f"No dataset is named “{name}” in this workspace.", 404, "not_found")
        return self._public(d)

    def resolve(self, name: str, version: int | None = None) -> dict[str, Any]:
        """The version record for `name` (the head unless a version is given)."""
        d = self.state()["datasets"].get(valid_name(name))
        if not d:
            raise EngineError(f"No dataset is named “{name}” in this workspace.", 404, "not_found")
        want = version or d["head"]
        hit = next((v for v in d["versions"] if v["version"] == want), None)
        if not hit:
            raise EngineError(f"“{name}” has no version {want}.", 404, "not_found")
        return hit

    def history(self, name: str, frm: int | None, to: int | None = None) -> dict[str, Any]:
        """What changed between two versions, along the versions' parents: `steps` lead from
        the versions' common ancestor to `to` (oldest first); `undone` are versions after the
        ancestor that `frm` had and `to` doesn't (an undo, or a different line of work)."""
        d = self.state()["datasets"].get(valid_name(name))
        if not d:
            raise EngineError(f"No dataset is named “{name}” in this workspace.", 404, "not_found")
        by = {v["version"]: v for v in d["versions"]}
        to = to or d["head"]
        if to not in by:
            raise EngineError(f"“{name}” has no version {to}.", 404, "not_found")

        def line(v: int | None) -> list[int]:
            out = []
            while v is not None and v in by and v not in out:
                out.append(v)
                v = by[v].get("parent")
            return out

        to_line = line(to)
        from_line = line(frm) if frm else []
        common = next((v for v in from_line if v in set(to_line)), None)
        steps = [by[v] for v in reversed(to_line[: to_line.index(common)] if common in to_line else to_line)]
        undone = [by[v] for v in (from_line[: from_line.index(common)] if common is not None else from_line)]
        return {"name": name, "from": frm, "to": to, "common": common, "steps": steps, "undone": undone,
                "complete": common is not None or not frm}

    def changes(self, after: int = 0, wait: float = 0.0, poll: float = 2.0) -> dict[str, Any]:
        """Activity after `seq`; waits up to `wait` seconds for something new."""
        deadline = time.monotonic() + max(0.0, min(wait, 55.0))
        while True:
            st = self.state()
            events = [e for e in st["log"] if e["seq"] > after]
            remaining = deadline - time.monotonic()
            if events or remaining <= 0:
                oldest = st["log"][0]["seq"] if st["log"] else st["seq"] + 1
                return {"seq": st["seq"], "events": events[:500], "truncated": after + 1 < oldest and after < st["seq"]}
            with self._changed:  # woken at once by writes on this instance; re-checks storage for other instances
                self._changed.wait(timeout=min(poll, remaining))

    # ---- writing ----
    def add_version(self, name: str, dataset_id: str, base: int | None, *, label: str, surface: str = "api",
                    actor: str | None = None, origin: str | None = None, operation: dict[str, Any] | None = None,
                    code: str | None = None, client_ref: str | None = None, rows: int | None = None,
                    columns: list[dict[str, Any]] | None = None, force: bool = False, code_language: str | None = None,
                    inputs: dict[str, int] | None = None) -> dict[str, Any]:
        valid_name(name)
        surface = surface if surface in SURFACES else "api"

        def change(st: dict[str, Any]) -> dict[str, Any]:
            d = st["datasets"].get(name)
            head = d["head"] if d else None
            if d and not force and base != head:
                raise EngineError(f"“{name}” changed since your version {base}: it is now at version {head}.", 409,
                                  "version_conflict")
            if d is None:
                d = st["datasets"][name] = {"name": name, "head": 0, "next": 1, "createdAt": now_iso(), "versions": []}
            v = {"version": d["next"], "datasetId": dataset_id, "parent": head, "label": (label or "")[:200],
                 "surface": surface, "actor": (actor or None) and actor[:200], "createdAt": now_iso(),
                 "operation": operation, "code": code[:20000] if code else None,
                 "codeLanguage": code_language if code and code_language in ("sql", "python", "r") else None,
                 # Other tables (name → version) this one was made from: the lineage.
                 "inputs": {k: int(v) for k, v in list((inputs or {}).items())[:50] if k != name and NAME_RE.fullmatch(k)} or None,
                 "clientRef": client_ref,
                 "rows": rows, "columns": columns[:500] if columns else None, "forced": bool(force and d["versions"] and base != head)}
            d["versions"].append(v)
            d["next"] += 1
            d["head"] = v["version"]
            self._trim(d)
            self._log(st, {"kind": "dataset.version", "name": name, "version": v["version"], "parent": head, "label": v["label"],
                           "surface": surface, "actor": v["actor"], "origin": origin, "forced": v["forced"]})
            return v

        return self._update(change)

    def set_head(self, name: str, version: int, base: int | None, *, surface: str = "api", actor: str | None = None,
                 origin: str | None = None, reason: str = "Switched version", force: bool = False) -> dict[str, Any]:
        valid_name(name)

        def change(st: dict[str, Any]) -> dict[str, Any]:
            d = st["datasets"].get(name)
            if not d:
                raise EngineError(f"No dataset is named “{name}” in this workspace.", 404, "not_found")
            if not force and base != d["head"]:
                raise EngineError(f"“{name}” changed since your version {base}: it is now at version {d['head']}.", 409,
                                  "version_conflict")
            if not any(v["version"] == version for v in d["versions"]):
                raise EngineError(f"“{name}” has no version {version}.", 404, "not_found")
            previous, d["head"] = d["head"], version
            self._log(st, {"kind": "dataset.head", "name": name, "version": version, "previous": previous, "label": reason[:200],
                           "surface": surface if surface in SURFACES else "api", "actor": actor, "origin": origin})
            return self._public(d)

        return self._update(change)

    def note(self, kind: str, **fields: Any) -> None:
        """Records something that happened elsewhere (a finished analysis, a saved model)."""
        def change(st: dict[str, Any]) -> None:
            self._log(st, {"kind": kind, **{k: v for k, v in fields.items() if v is not None}})

        try:
            self._update(change)
        except Exception:  # noqa: BLE001 - activity notes must never fail the work they describe
            import logging

            logging.getLogger("engine").exception("catalog note failed")

    # ---- internals ----
    def _update(self, change: Callable[[dict[str, Any]], Any], attempts: int = 20) -> Any:
        for i in range(attempts):
            data, token = self.storage.get_versioned(KEY)
            st = json.loads(data) if data else empty_state()
            out = change(st)
            if self.storage.put_if(KEY, json.dumps(st).encode(), token):
                with self._changed:
                    self._changed.notify_all()
                return out
            time.sleep(min(0.05 * (i + 1), 0.5))  # another writer got there first: re-read and re-apply
        raise EngineError("The workspace is busy; try again.", 503, "busy")

    @staticmethod
    def _log(st: dict[str, Any], event: dict[str, Any]) -> None:
        st["seq"] += 1
        st["log"].append({"seq": st["seq"], "at": now_iso(), **{k: v for k, v in event.items() if v is not None}})
        if len(st["log"]) > LOG_KEEP:
            del st["log"][: len(st["log"]) - LOG_KEEP]

    @staticmethod
    def _trim(d: dict[str, Any]) -> None:
        if len(d["versions"]) > VERSIONS_KEEP:
            keep = {d["versions"][0]["version"], d["head"]}
            excess = len(d["versions"]) - VERSIONS_KEEP
            d["versions"] = [v for i, v in enumerate(d["versions"]) if v["version"] in keep or i >= excess + 1]

    @staticmethod
    def _public(d: dict[str, Any]) -> dict[str, Any]:
        head = next((v for v in d["versions"] if v["version"] == d["head"]), None)
        return {"name": d["name"], "head": d["head"], "createdAt": d.get("createdAt"), "current": head,
                "versions": [{k: v[k] for k in ("version", "datasetId", "parent", "label", "surface", "actor", "createdAt", "rows",
                                                "clientRef", "forced", "inputs", "codeLanguage") if k in v} for v in d["versions"]]}
