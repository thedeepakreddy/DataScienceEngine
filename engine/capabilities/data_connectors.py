"""Bringing data in: from a URL, Cloud Storage, BigQuery, PostgreSQL or MySQL.

Each connector streams the data into a new Parquet dataset in batches, so a
large table never has to fit in memory. Passwords are never stored (the
manifest redacts them). Private and internal network addresses are refused
unless ENGINE_ALLOW_PRIVATE_NETWORK=1 (to stop the engine being used to reach
its own infrastructure).
"""
from __future__ import annotations

import ipaddress
import os
import re
import socket
import tempfile
import urllib.parse
from typing import Any, Literal

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from pydantic import BaseModel, Field, model_validator

from ..core import EngineError
from ..dbconn import ipv6_only, parse_db_url, read_only
from ..registry import capability

MAX_DOWNLOAD_BYTES = int(float(os.environ.get("ENGINE_MAX_UPLOAD_MB", "2048")) * 1024 * 1024)
BATCH_ROWS = 100_000


def _public_host(host: str) -> None:
    if os.environ.get("ENGINE_ALLOW_PRIVATE_NETWORK") == "1":
        return
    if not host:
        raise EngineError("The address has no host.")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as err:
        raise EngineError(f"Couldn't find the host “{host}”.") from err
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            raise EngineError(f"“{host}” is a private or internal address, which the engine doesn't connect to.")


class UrlParams(BaseModel):
    url: str = Field(..., max_length=4000)
    format: Literal["auto", "csv", "tsv", "json", "jsonl", "parquet", "xlsx", "html"] = "auto"
    name: str | None = None


@capability("connect.url", "connect", "Import from a web address",
            "Downloads a data file from a public web address into a new dataset: CSV, TSV, JSON, Parquet or Excel, "
            "also zipped or gzipped. Share links from GitHub, Google Sheets, Google Drive, Dropbox, OneDrive, Box and "
            "Hugging Face work as they are, and a web page gives its biggest table.",
            UrlParams, needs_dataset=False, heavy=True, cacheable=False, tags=["import"])
def from_url(ctx, p: UrlParams):
    from .. import urlfetch as uf

    path, cleanup = None, []
    try:
        path, final, hint = uf.download(p.url, MAX_DOWNLOAD_BYTES, _public_host, ctx.check)
        cleanup.append(path)
        data, ext, more, inside = uf.resolve(path, p.format, final, hint)
        cleanup += more
        name = p.name or uf.nice_name(final, f"|{inside}" if inside else hint)
        parts = urllib.parse.urlsplit(final)
        source = {"kind": "url", "url": f"{parts.scheme}://{parts.netloc}{parts.path}"}
        if ext == ".html":
            meta = ctx.datasets.ingest_frame(uf.html_tables(data, final), name, source)
        elif ext == ".json" and (records := _wrapped_records(data)) is not None:
            meta = ctx.datasets.ingest_frame(pd.json_normalize(records), name, source)
        elif ext == ".xls":
            try:
                frame = pd.read_excel(data)
            except ImportError as err:
                raise EngineError("Old .xls Excel files can't be read here. Save it as .xlsx or CSV and try again.") from err
            meta = ctx.datasets.ingest_frame(frame, name, source)
        else:
            meta = ctx.datasets.ingest_file(data, f"{name}{ext}", name, source)
        size = os.path.getsize(path)
    except uf.FetchError as err:
        raise EngineError(str(err), err.status, err.code) from err
    except requests.RequestException as err:
        raise EngineError(f"Couldn't download: {type(err).__name__}. Check the address and that the site is public.") from err
    finally:
        for f in cleanup:
            if f and os.path.exists(f):
                os.unlink(f)
    return {"dataset": meta, "bytes": size}


def _wrapped_records(path: str) -> list[dict[str, Any]] | None:
    """Records inside a JSON object ({"data": [...]}, {"results": {"items": [...]}}); None when it isn't one."""
    import json

    if os.path.getsize(path) > 300 * 1024 * 1024:
        return None
    with open(path, "rb") as f:
        head = f.read(1).lstrip() or b""
        if head != b"{":
            f.seek(0)
            if f.read(64).lstrip()[:1] != b"{":
                return None
        f.seek(0)
        try:
            body = json.load(f)
        except ValueError:
            return None
    if not isinstance(body, dict):
        return None

    def find(obj, depth):
        if isinstance(obj, list) and obj and all(isinstance(x, dict) for x in obj[:50]):
            return obj
        if isinstance(obj, dict) and depth < 3:
            lists = [find(v, depth + 1) for v in obj.values()]
            lists = [x for x in lists if x]
            return max(lists, key=len) if lists else None
        return None

    return find(body, 0) or [body]


class ApiParams(BaseModel):
    url: str = Field(..., max_length=2000, description="The API address that returns JSON (https://…).")
    auth: Literal["none", "bearer", "header", "query", "basic"] = Field("none", description="How the key is sent.")
    api_key: str | None = Field(None, description="The key or token (never stored).")
    key_name: str | None = Field(None, max_length=100, description="Header or query parameter name for the key (X-API-Key / api_key when empty).")
    username: str | None = Field(None, max_length=200, description="For basic sign-in.")
    password: str | None = Field(None, description="For basic sign-in (never stored).")
    records_path: str | None = Field(None, max_length=200, description="Where the list of records is, e.g. data.items (found automatically when empty).")
    pagination: Literal["none", "page", "offset", "next_link", "cursor"] = "none"
    page_param: str | None = Field(None, max_length=100, description="page / offset / cursor parameter name (page, offset, cursor when empty).")
    page_size: int = Field(100, ge=1, le=10_000, description="Rows asked for per page (offset paging).")
    size_param: str | None = Field(None, max_length=100, description="Page-size parameter name (limit when empty).")
    next_path: str | None = Field(None, max_length=200, description="Where the next link or cursor is in the response, e.g. next or meta.next_cursor.")
    max_pages: int = Field(50, ge=1, le=1000)
    name: str | None = None


def _dig(obj: Any, path: str | None) -> Any:
    for part in [p for p in (path or "").split(".") if p]:
        if isinstance(obj, list) and part.isdigit():
            obj = obj[int(part)] if int(part) < len(obj) else None
        elif isinstance(obj, dict):
            obj = obj.get(part)
        else:
            return None
    return obj


def _records(body: Any, path: str | None) -> list[dict[str, Any]]:
    """The list of records in a JSON response: at `path`, or the response itself, or its first list."""
    found = _dig(body, path) if path else body
    if isinstance(found, dict) and not path:
        found = next((v for v in found.values() if isinstance(v, list) and (not v or isinstance(v[0], dict))), [found])
    if isinstance(found, dict):
        found = [found]
    if not isinstance(found, list):
        raise EngineError(f"No list of records at “{path or 'the top'}” in the response.")
    return [r if isinstance(r, dict) else {"value": r} for r in found]


@capability("connect.api", "connect", "Import from an API",
            "Reads records from a JSON API: with a key or token (header, query or bearer) or basic sign-in, following page numbers, offsets, next links or cursors, and flattening nested fields into columns. Keys are used for this request only and never stored.",
            ApiParams, needs_dataset=False, heavy=True, cacheable=False, tags=["import", "api"])
def from_api(ctx, p: ApiParams):
    if urllib.parse.urlparse(p.url).scheme not in ("https", "http"):
        raise EngineError("Use an http(s) address.")
    headers = {"Accept": "application/json", "User-Agent": "DataScienceEngine"}
    query: dict[str, Any] = {}
    auth = None
    if p.auth != "none" and p.auth != "basic" and not p.api_key:
        raise EngineError("Enter the key or token.")
    if p.auth == "bearer":
        headers["Authorization"] = f"Bearer {p.api_key}"
    elif p.auth == "header":
        headers[p.key_name or "X-API-Key"] = str(p.api_key)
    elif p.auth == "query":
        query[p.key_name or "api_key"] = p.api_key
    elif p.auth == "basic":
        auth = (p.username or "", p.password or "")

    rows: list[dict[str, Any]] = []
    url: str | None = p.url
    page_param = p.page_param or {"page": "page", "offset": "offset", "cursor": "cursor"}.get(p.pagination, "page")
    page, offset, cursor, pages = 1, 0, None, 0
    while url and pages < p.max_pages:
        _public_host(urllib.parse.urlparse(url).hostname or "")
        params = dict(query)
        if p.pagination == "page":
            params[page_param] = page
        elif p.pagination == "offset":
            params[page_param] = offset
            params[p.size_param or "limit"] = p.page_size
        elif p.pagination == "cursor" and cursor:
            params[page_param] = cursor
        try:
            r = requests.get(url, headers=headers, params=params, auth=auth, timeout=(10, 60), allow_redirects=False)
        except requests.RequestException as err:
            raise EngineError(f"Couldn't reach the API: {err}") from err
        if r.status_code in (401, 403):
            raise EngineError(f"The API refused the request (HTTP {r.status_code}): check the key and how it's sent.")
        if r.status_code != 200:
            raise EngineError(f"The API answered HTTP {r.status_code}.")
        try:
            body = r.json()
        except ValueError as err:
            raise EngineError("The API didn't return JSON.") from err
        batch = _records(body, p.records_path)
        rows.extend(batch)
        pages += 1
        ctx.progress(min(0.95, pages / p.max_pages), f"Read {len(rows):,} records from {pages} page(s)")
        ctx.check()
        if len(rows) > 2_000_000:
            raise EngineError("More than 2 million records; narrow the request.", 413, "too_large")
        if p.pagination == "none" or not batch:
            break
        if p.pagination == "page":
            page += 1
        elif p.pagination == "offset":
            offset += len(batch)
            if len(batch) < p.page_size:
                break
        elif p.pagination == "next_link":
            nxt = _dig(body, p.next_path or "next") or r.links.get("next", {}).get("url")
            url = urllib.parse.urljoin(url, nxt) if isinstance(nxt, str) and nxt else None
            query = {k: v for k, v in query.items() if p.auth == "query" and k == (p.key_name or "api_key")}
        elif p.pagination == "cursor":
            cursor = _dig(body, p.next_path or "next_cursor")
            if not cursor:
                break
    if not rows:
        raise EngineError("The API returned no records.")
    df = pd.json_normalize(rows, sep=".")
    parsed = urllib.parse.urlparse(p.url)
    meta = ctx.datasets.ingest_frame(df, p.name or (parsed.netloc + parsed.path).strip("/").replace("/", " ") or "api",
                                     {"kind": "api", "url": f"{parsed.scheme}://{parsed.netloc}{parsed.path}", "pages": pages})
    return {"dataset": meta, "records": len(rows), "pages": pages, "columns": list(df.columns)[:200]}


def check_gcs_access(bucket: str, path: str) -> None:
    """The engine's own bucket holds every workspace's data, so from it a workspace may only import
    files it uploaded itself (POST /v2/datasets/upload-url). Other buckets are read with whatever
    access their owner gave the engine's service account."""
    from ..api import state

    storage = state.storage
    if getattr(storage, "kind", "") != "gcs":
        return
    if bucket == storage.bucket.name and not path.startswith(storage._k("uploads/")):
        raise EngineError("From the engine's own bucket you can only import files you uploaded to this workspace.", 403, "forbidden")


class GcsParams(BaseModel):
    uri: str = Field(..., pattern=r"^gs://[^/]+/.+", description="gs://bucket/path/file.csv")
    name: str | None = None


@capability("connect.gcs", "connect", "Import from Cloud Storage",
            "Reads a CSV, JSON, Parquet or Excel file from Google Cloud Storage (the engine's service account needs read access).",
            GcsParams, needs_dataset=False, heavy=True, cacheable=False, tags=["import"])
def from_gcs(ctx, p: GcsParams):  # pragma: no cover - needs Google Cloud credentials
    from google.cloud import storage as gcs

    bucket, _, path = p.uri[5:].partition("/")
    check_gcs_access(bucket, path)
    tmp = tempfile.NamedTemporaryFile(suffix=os.path.splitext(path)[1] or ".csv", delete=False).name
    try:
        blob = gcs.Client().bucket(bucket).blob(path)
        if not blob.exists():
            raise EngineError(f"{p.uri} wasn't found or isn't readable.")
        blob.reload()
        if (blob.size or 0) > MAX_DOWNLOAD_BYTES:
            raise EngineError("The file is larger than the upload limit.", 413, "too_large")
        blob.download_to_filename(tmp)
        return {"dataset": ctx.datasets.ingest_file(tmp, os.path.basename(path), p.name or os.path.basename(path), {"kind": "gcs", "uri": p.uri})}
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class BigQueryParams(BaseModel):
    query: str = Field(..., max_length=100_000, description="A BigQuery Standard SQL SELECT. Summarise in BigQuery to bring back only what's needed.")
    project: str | None = None
    max_rows: int = Field(5_000_000, ge=1, le=50_000_000)
    name: str = "bigquery"


@capability("connect.bigquery", "connect", "Import from BigQuery",
            "Runs a SELECT in BigQuery (where billions of rows can be summarised for free up to the monthly quota) and streams the result into a new dataset.",
            BigQueryParams, needs_dataset=False, heavy=True, cacheable=False, tags=["import", "big data"])
def from_bigquery(ctx, p: BigQueryParams):  # pragma: no cover - needs Google Cloud credentials
    from google.cloud import bigquery

    if not p.query.lstrip().lower().startswith(("select", "with")):
        raise EngineError("Only SELECT queries can be imported.")
    try:
        client = bigquery.Client(project=p.project)
        job = client.query(p.query)
        ctx.progress(0.1, "Querying BigQuery")
        table = job.result(max_results=p.max_rows).to_arrow()
    except Exception as err:  # noqa: BLE001 - Google's errors become a readable message
        raise EngineError(bigquery_error_text(err)) from err
    ctx.progress(0.7, f"{table.num_rows:,} rows received")
    return {"dataset": _write_batches(ctx, [table], p.name, {"kind": "bigquery"}), "bytesProcessed": job.total_bytes_processed}


def bigquery_error_text(err: Exception) -> str:
    """Plain words for a BigQuery failure, so the person knows what to fix."""
    msg = str(err)
    low = msg.lower()
    first = msg.splitlines()[0][:300] if msg else type(err).__name__
    if "default credentials" in low or "could not automatically determine credentials" in low:
        return "The engine has no Google Cloud sign-in for BigQuery here."
    if "project" in low and ("not found" in low or "must be specified" in low or "could not determine" in low):
        return "Enter a billing project: the Google Cloud project that pays for the query."
    if "has not been used" in low or "is disabled" in low:
        return "The BigQuery API is off in that project. Turn it on in Google Cloud, then try again."
    if "access denied" in low or "permission" in low or "403" in low:
        return f"BigQuery refused the query: the engine's account needs the BigQuery Job User role in the billing project. ({first})"
    if "not found" in low or "404" in low:
        return f"BigQuery couldn't find a table in the query. ({first})"
    if "syntax error" in low or "400" in low or "invalid" in low:
        return f"BigQuery couldn't run that query. ({first})"
    return f"The BigQuery query failed. ({first})"


class SqlParams(BaseModel):
    url: str | None = Field(None, max_length=4000, description="A connection link (postgresql://user:pass@host:5432/db or mysql://…). Fills the fields below.")
    engine: Literal["postgresql", "mysql"] = "postgresql"
    host: str = ""
    port: int | None = Field(None, ge=1, le=65535)
    database: str = ""
    user: str = ""
    password: str = ""
    query: str = Field(..., max_length=100_000)
    max_rows: int = Field(5_000_000, ge=1, le=50_000_000)
    ssl: bool = True
    ssl_mode: Literal["prefer", "require", "verify-full", "disable"] | None = Field(
        None, description="Overrides ssl: prefer, require, verify-full or disable. Taken from the connection link when it has sslmode.")
    name: str = "database"

    @model_validator(mode="after")
    def _from_url(self):
        _fill_from_url(self)
        return self


@capability("connect.sql", "connect", "Import from a database",
            "Runs a read-only SELECT on PostgreSQL or MySQL and streams the result into a new dataset in batches.",
            SqlParams, needs_dataset=False, heavy=True, cacheable=False, tags=["import"])
def from_sql(ctx, p: SqlParams):
    if not p.query.lstrip().lower().startswith(("select", "with")):
        raise EngineError("Only SELECT queries can be imported.")
    _public_host(p.host)
    from sqlalchemy import text

    mode = getattr(p, "ssl_mode", None) or ("prefer" if p.ssl else "disable")
    try:
        with read_only(p.engine, p.host, p.port, p.database, p.user, p.password, mode, timeout_ms=600_000) as conn:
            result = conn.execution_options(stream_results=True).execute(text(p.query))
            cols = list(result.keys())

            def batches():
                seen = 0
                while seen < p.max_rows:
                    chunk = result.fetchmany(min(BATCH_ROWS, p.max_rows - seen))
                    if not chunk:
                        break
                    seen += len(chunk)
                    ctx.progress(min(0.9, seen / p.max_rows), f"{seen:,} rows read")
                    yield pa.Table.from_pylist([dict(zip(cols, r)) for r in chunk])

            meta = _write_batches(ctx, batches(), p.name, {"kind": p.engine, "host": p.host, "database": p.database})
    except EngineError:
        raise
    except Exception as err:  # noqa: BLE001 - driver errors become a readable message
        code = classify_db_error(str(err), p.host)
        if code in ("failed",):
            raise EngineError(f"The database query failed: {str(err).splitlines()[0]}") from err
        raise EngineError(_ERROR_TEXT[code]) from err
    return {"dataset": meta}


class TablesParams(BaseModel):
    url: str | None = Field(None, max_length=4000, description="A connection link (postgresql://user:pass@host:5432/db or mysql://…). Fills the fields below.")
    engine: Literal["postgresql", "mysql"] = "postgresql"
    host: str = Field("", max_length=253)
    port: int | None = Field(None, ge=1, le=65535)
    database: str = Field("", max_length=128)
    user: str = Field("", max_length=128)
    password: str = Field("", max_length=1024)
    ssl_mode: Literal["prefer", "require", "verify-full", "disable"] = "prefer"
    max_tables: int = Field(500, ge=1, le=2000)

    @model_validator(mode="after")
    def _from_url(self):
        _fill_from_url(self)
        return self


def _fill_from_url(p) -> None:
    """Fills host, port, database, user, password (and SSL) from p.url; checks the required fields."""
    if p.url and p.url.strip():
        try:
            got = parse_db_url(p.url)
        except ValueError as err:
            raise ValueError(str(err)) from err
        p.engine = got["engine"]
        p.host = got["host"]
        p.port = got["port"] or p.port
        p.database = got["database"] or p.database
        p.user = got["user"] or p.user
        p.password = got["password"] or p.password
        if hasattr(p, "ssl_mode") and "ssl_mode" not in p.model_fields_set:
            p.ssl_mode = got["ssl_mode"]
        elif hasattr(p, "ssl") and got["ssl_mode"] == "disable":
            p.ssl = False
    p.host = (p.host or "").strip().lower()
    for field, label in (("host", "host"), ("database", "database name"), ("user", "user name")):
        if not (getattr(p, field) or "").strip():
            raise ValueError(f"Enter the {label}, or paste a connection link.")


# Driver messages become one of these codes, so the app can say what to fix in plain words.
_ERROR_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("auth", ("password authentication failed", "access denied", "authentication failed", "no password supplied", "(1045")),
    # Only a missing database, not a missing table or column ("relation ... does not exist").
    ("database", ("unknown database", "(1049")),
    ("timeout", ("timeout expired", "timed out", "canceling statement due to statement timeout", "max_execution_time")),
    ("ssl", ("ssl", "certificate", "tls")),
    ("unreachable", ("connection refused", "could not translate host", "name or service not known", "no route to host",
                     "can't connect", "network is unreachable", "(2003", "(2005", "could not connect")),
]
_ERROR_TEXT = {
    "auth": "The user name or password is wrong.",
    "database": "That database doesn't exist on the server.",
    "timeout": "The database didn't answer in time.",
    "ssl": "The secure (SSL) connection failed. Check the SSL setting.",
    "unreachable": "Can't reach the host. Check the address and port, and that it accepts connections from the internet.",
    "private_host": "That is a private or internal address, which the engine doesn't connect to.",
    "failed": "The database refused the connection.",
    "ipv6_only": "This host only has an IPv6 address, which the engine can't reach. Use a connection string with an IPv4 address (in Supabase: Connect, then the Session pooler string).",
}


def classify_db_error(message: str, host: str | None = None) -> str:
    low = message.lower()
    if re.search(r'database "[^"]*" does not exist', low):
        return "database"
    for code, needles in _ERROR_PATTERNS:
        if any(n in low for n in needles):
            if code == "unreachable" and host and ipv6_only(host):
                return "ipv6_only"
            return code
    return "failed"


def _list_tables(p: TablesParams) -> dict[str, Any]:
    from sqlalchemy import text

    with read_only(p.engine, p.host, p.port, p.database, p.user, p.password, p.ssl_mode, timeout_ms=10_000) as conn:
        if p.engine == "postgresql":
            rows = conn.execute(text(
                "SELECT table_schema, table_name, column_name, data_type FROM information_schema.columns "
                "WHERE table_schema NOT IN ('pg_catalog', 'information_schema') AND table_schema NOT LIKE 'pg\\_%' "
                "ORDER BY table_schema, table_name, ordinal_position LIMIT 50000")).all()
            can_write = bool(conn.execute(text(
                "SELECT coalesce(bool_or(has_table_privilege(c.oid, 'INSERT, UPDATE, DELETE')), false) FROM pg_class c "
                "JOIN pg_namespace n ON n.oid = c.relnamespace WHERE c.relkind IN ('r', 'p') "
                "AND n.nspname NOT IN ('pg_catalog', 'information_schema') AND n.nspname NOT LIKE 'pg\\_%'")).scalar())
            version = str(conn.execute(text("SHOW server_version")).scalar())
        else:
            rows = conn.execute(text(
                "SELECT table_schema, table_name, column_name, data_type FROM information_schema.columns "
                "WHERE table_schema = DATABASE() ORDER BY table_name, ordinal_position LIMIT 50000")).all()
            grants = " ".join(str(r[0]) for r in conn.execute(text("SHOW GRANTS")).all()).upper()
            can_write = any(w in grants for w in ("ALL PRIVILEGES", "INSERT", "UPDATE", "DELETE"))
            version = str(conn.execute(text("SELECT VERSION()")).scalar())
    tables: dict[tuple[str, str], list[dict[str, str]]] = {}
    for schema, table, column, kind in rows:
        tables.setdefault((schema, table), []).append({"name": column, "type": kind})
    listed = [{"schema": s, "name": t, "columns": cols} for (s, t), cols in list(tables.items())[: p.max_tables]]
    return {"ok": True, "tables": listed, "table_count": len(tables), "truncated": len(tables) > p.max_tables,
            "can_write": can_write, "server_version": version}


@capability("connect.tables", "connect", "Look inside a database",
            "Connects to PostgreSQL or MySQL read-only and lists its tables and columns, without reading any rows. "
            "Says whether the user could write, so you can switch to a read-only user.",
            TablesParams, needs_dataset=False, cacheable=False, tags=["import"])
def list_tables(ctx, p: TablesParams):
    try:
        _public_host(p.host)
    except EngineError as err:
        code = "unreachable" if "Couldn't find" in str(err) else "private_host"
        return {"ok": False, "error": code, "message": _ERROR_TEXT[code]}
    try:
        return _list_tables(p)
    except Exception as err:  # noqa: BLE001 - driver errors become a code and a plain sentence
        code = classify_db_error(str(err), p.host)
        return {"ok": False, "error": code, "message": _ERROR_TEXT[code]}


def _write_batches(ctx, tables, name, source):
    out = tempfile.NamedTemporaryFile(suffix=".parquet", delete=False).name
    writer = None
    try:
        for t in tables:
            if t is None or t.num_rows == 0:
                continue
            if writer is None:
                writer = pq.ParquetWriter(out, t.schema, compression="zstd")
            elif t.schema != writer.schema:
                t = t.cast(writer.schema)
            writer.write_table(t)
            ctx.check()
    finally:
        if writer:
            writer.close()
    if writer is None:
        os.unlink(out)
        raise EngineError("The query returned no rows.")
    return ctx.datasets.ingest_parquet(out, name, source)
