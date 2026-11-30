"""Tenants: every user or organisation gets its own, fully separate engine.

The caller (normally the studio's server, which already holds the engine token)
names the tenant in the `X-Engine-Tenant` header. Everything that tenant
creates (datasets, models, runs, jobs, cached results, schedules and the audit
log) is kept under `tenants/<id>/` in storage, so one tenant can never list,
read, change or delete another tenant's work. Requests without the header use
the legacy, shared space at the root of storage; `ENGINE_REQUIRE_TENANT=1`
refuses them instead (recommended for any public or multi-customer deployment).

The tenant travels with the request in a context variable. Background jobs
copy it (see `Jobs.submit`), so a job always writes to the tenant that started it.
"""
from __future__ import annotations

import contextlib
import contextvars
import os
import re
import time
from collections.abc import Iterator

from .core import EngineError

TENANT_HEADER = "x-engine-tenant"
TENANT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{2,63}$")
TENANT_ROOT = "tenants"
# Routes any caller may use without a tenant: they describe the engine, not anyone's data.
TENANT_FREE_PATHS = {"/v2/info", "/v2/capabilities", "/v2/text-models", "/v2/schedules/tick"}

_current: contextvars.ContextVar[str | None] = contextvars.ContextVar("engine_tenant", default=None)


def current_tenant() -> str | None:
    return _current.get()


def valid_tenant(tenant: str | None) -> str | None:
    if tenant is None or tenant == "":
        return None
    if not TENANT_RE.fullmatch(tenant):
        raise EngineError("X-Engine-Tenant must be 3–64 letters, digits, '-' or '_', starting with a letter or digit.", 400, "bad_tenant")
    return tenant


@contextlib.contextmanager
def tenant_scope(tenant: str | None) -> Iterator[None]:
    token = _current.set(tenant)
    try:
        yield
    finally:
        _current.reset(token)


def require_tenant() -> bool:
    return os.environ.get("ENGINE_REQUIRE_TENANT", "0") == "1"


def tenant_quota_bytes() -> int | None:
    mb = float(os.environ.get("ENGINE_TENANT_MAX_MB", "0") or 0)
    return int(mb * 1024 * 1024) if mb > 0 else None


def anon_ttl_days() -> float:
    """Workspaces whose id starts with `anon-` are erased after this many days without activity (0 = never)."""
    return float(os.environ.get("ENGINE_ANON_TTL_DAYS", "30") or 0)


class PrefixedStorage:
    """A view of a storage that keeps every key under one prefix."""

    def __init__(self, base, prefix: str) -> None:
        self.base = base
        self.prefix = prefix.strip("/")
        self.kind = base.kind

    def _key(self, key: str) -> str:
        return f"{self.prefix}/{key.lstrip('/')}"

    def put(self, key: str, data: bytes) -> None:
        self.base.put(self._key(key), data)

    def put_file(self, key: str, path: str) -> None:
        self.base.put_file(self._key(key), path)

    def get(self, key: str) -> bytes:
        return self.base.get(self._key(key))

    def exists(self, key: str) -> bool:
        return self.base.exists(self._key(key))

    def delete(self, key: str) -> None:
        self.base.delete(self._key(key))

    def list(self, prefix: str) -> list[str]:
        start = len(self.prefix) + 1
        return [k[start:] for k in self.base.list(self._key(prefix) if prefix.strip("/") else self.prefix)]

    def local_path(self, key: str) -> str:
        return self.base.local_path(self._key(key))

    def get_versioned(self, key: str) -> tuple[bytes | None, str | None]:
        return self.base.get_versioned(self._key(key))

    def put_if(self, key: str, data: bytes, token: str | None) -> bool:
        return self.base.put_if(self._key(key), data, token)

    # Cloud Storage specifics, used by the signed-upload route.
    @property
    def bucket(self):
        return self.base.bucket

    def _k(self, key: str) -> str:
        return self.base._k(self._key(key))


class LastSeen:
    """Remembers when each tenant was last active (at most one write per tenant an hour)."""

    def __init__(self, base) -> None:
        self.base = base
        self._written: dict[str, float] = {}

    def touch(self, tenant: str) -> None:
        now = time.time()
        if now - self._written.get(tenant, 0) < 3600:
            return
        self._written[tenant] = now
        try:
            self.base.put(f"tenant-index/{tenant}.seen", str(now).encode())
        except OSError:
            pass

    def all(self) -> dict[str, float]:
        out = {}
        for key in self.base.list("tenant-index"):
            if key.endswith(".seen"):
                tenant = key.rsplit("/", 1)[-1][:-5]
                try:
                    out[tenant] = float(self.base.get(key).decode())
                except (FileNotFoundError, ValueError):
                    continue
        return out

    def forget(self, tenant: str) -> None:
        self._written.pop(tenant, None)
        self.base.delete(f"tenant-index/{tenant}.seen")
