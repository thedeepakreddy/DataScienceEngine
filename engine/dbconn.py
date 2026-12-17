"""One way to open a PostgreSQL or MySQL connection, used by every database capability.

- SSL modes: ``prefer`` (use SSL when the server offers it), ``require``, ``verify-full``, ``disable``.
- No startup ``options``: connection poolers (PgBouncer, Supabase's pooler, Neon's pooled host)
  refuse them. Read-only, the statement timeout and the time zone are set inside the transaction
  with ``SET LOCAL``, which also works with transaction pooling.
- ``parse_db_url`` reads a connection link (postgres://, postgresql+psycopg://, mysql://, jdbc:…).
"""
from __future__ import annotations

import socket
import urllib.parse
from contextlib import contextmanager
from typing import Any, Iterator

SSL_MODES = ("prefer", "require", "verify-full", "disable")
DEFAULT_PORT = {"postgresql": 5432, "mysql": 3306}

_SCHEMES = {
    "postgres": "postgresql", "postgresql": "postgresql", "pgsql": "postgresql", "psql": "postgresql",
    "cockroachdb": "postgresql", "timescale": "postgresql", "mysql": "mysql", "mariadb": "mysql", "mysqlx": "mysql",
}


def _ssl_from(params: dict[str, str]) -> str | None:
    v = (params.get("sslmode") or params.get("ssl-mode") or params.get("ssl_mode") or params.get("sslaccept")
         or params.get("ssl") or "").lower()
    if not v:
        return None
    if v in ("disable", "disabled", "false", "0", "off"):
        return "disable"
    if v in ("allow", "prefer", "preferred"):
        return "prefer"
    if v in ("verify-full", "verify_identity", "verify-identity", "strict", "verify-ca", "verify_ca"):
        return "verify-full"
    return "require"


def parse_db_url(url: str) -> dict[str, Any]:
    """The parts of a connection link. Raises ValueError with a plain sentence when it can't."""
    raw = (url or "").strip().strip("\"'`")
    if raw.lower().startswith("jdbc:"):
        raw = raw[5:]
    if "://" not in raw:
        raise ValueError("A connection link starts with postgresql:// or mysql://.")
    scheme, rest = raw.split("://", 1)
    base = scheme.lower().split("+")[0]
    engine = _SCHEMES.get(base)
    if not engine:
        raise ValueError(f"“{scheme}” links aren't supported. Use PostgreSQL or MySQL.")
    query = ""
    if "?" in rest:
        rest, query = rest.split("?", 1)
    # The user info ends at the last @ (a password pasted raw may hold @ or /).
    at = rest.rfind("@")
    userinfo, hostpart = (rest[:at], rest[at + 1:]) if at >= 0 else ("", rest)
    hostport, _, path = hostpart.partition("/")
    params = {urllib.parse.unquote(k).lower(): urllib.parse.unquote(v)
              for k, _, v in (kv.partition("=") for kv in query.split("&") if kv)}
    host, port = hostport.split(",")[0], None
    if host.startswith("["):
        h, _, tail = host[1:].partition("]")
        host, port = h, tail.lstrip(":") or None
    elif host.count(":") == 1:
        host, port = host.split(":")
    user = password = None
    if userinfo:
        u, sep, pw = userinfo.partition(":")
        user = urllib.parse.unquote(u) or None
        password = urllib.parse.unquote(pw) if sep else None
    user = user or params.get("user") or params.get("username")
    password = password if password is not None else params.get("password")
    database = urllib.parse.unquote(path.split("/")[0]) or params.get("dbname") or params.get("database")
    if not host:
        raise ValueError("The link has no host.")
    if port is not None and not (str(port).isdigit() and 1 <= int(port) <= 65535):
        raise ValueError("The port in the link isn't a number from 1 to 65535.")
    return {"engine": engine, "host": host.lower(), "port": int(port) if port else None, "database": database or None,
            "user": user or None, "password": password or "", "ssl_mode": _ssl_from(params) or "prefer"}


def ipv6_only(host: str) -> bool:
    """True when the name has IPv6 addresses but no IPv4 one (Supabase's direct host, for example)."""
    try:
        fams = {i[0] for i in socket.getaddrinfo(host, None)}
    except OSError:
        return False
    return socket.AF_INET6 in fams and socket.AF_INET not in fams


@contextmanager
def read_only(engine_kind: str, host: str, port: int | None, database: str, user: str, password: str,
              ssl_mode: str = "prefer", timeout_ms: int = 10_000, utc: bool = False) -> Iterator[Any]:
    """A read-only connection inside one transaction that is rolled back at the end."""
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import URL
    from sqlalchemy.pool import NullPool

    mode = ssl_mode if ssl_mode in SSL_MODES else "prefer"
    if engine_kind == "postgresql":
        url = URL.create("postgresql+psycopg", username=user, password=password or None, host=host, port=port, database=database)
        args: dict[str, Any] = {"sslmode": mode, "connect_timeout": 10, "application_name": "datascience-studio"}
    else:
        url = URL.create("mysql+pymysql", username=user, password=password or None, host=host, port=port, database=database)
        args = {"connect_timeout": 10, "read_timeout": max(15, timeout_ms // 1000 + 10)}
        if mode != "disable":
            # PyMySQL uses TLS when the server offers it; verify-full also checks the name.
            args["ssl"] = {"check_hostname": mode == "verify-full"}
    engine = create_engine(url, connect_args=args, poolclass=NullPool)
    try:
        with engine.connect() as conn:
            if engine_kind == "postgresql":
                conn.execute(text("SET TRANSACTION READ ONLY"))
                conn.execute(text(f"SET LOCAL statement_timeout = {int(timeout_ms)}"))
                if utc:
                    conn.execute(text("SET LOCAL TimeZone = 'UTC'"))
            else:
                conn.execute(text(f"SET SESSION MAX_EXECUTION_TIME={int(timeout_ms)}"))
                if utc:
                    conn.execute(text("SET time_zone = '+00:00'"))
                conn.execute(text("START TRANSACTION READ ONLY"))
            try:
                yield conn
            finally:
                try:
                    conn.execute(text("ROLLBACK"))
                except Exception:  # noqa: BLE001 - the connection may already be gone
                    pass
    finally:
        engine.dispose()
