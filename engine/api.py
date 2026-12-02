"""The /v2 API: datasets, capabilities, runs and jobs."""
from __future__ import annotations

import hmac
import importlib
import json
import logging
import os
import pkgutil
import re
import tempfile
import threading
import time
import uuid
from typing import Any, Literal

from fastapi import APIRouter, File, Form, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware

from . import ENGINE_VERSION
from .core import EngineError, library_versions
from .datasets import Datasets
from .jobs import Jobs
from .models import ModelStore
from .registry import REGISTRY, Context, cache_key, execute, get, parse_params
from .storage import make_storage
from .tenancy import (
    TENANT_FREE_PATHS,
    TENANT_HEADER,
    TENANT_ROOT,
    WORKSPACE_TOKEN_DENIED,
    WORKSPACE_TOKEN_HEADER,
    LastSeen,
    PrefixedStorage,
    anon_ttl_days,
    current_tenant,
    require_tenant,
    tenant_quota_bytes,
    tenant_scope,
    valid_tenant,
    verify_workspace_token,
)
from .tracking import AuditLog, Runs

log = logging.getLogger("engine")


class EngineState:
    """One tenant's engine: its datasets, jobs, models, runs, audit log and schedules."""

    def __init__(self, storage, pool=None, tenant: str | None = None) -> None:
        self.storage = storage
        self.tenant = tenant
        self.datasets = Datasets(self.storage, tenant_quota_bytes() if tenant else None)
        self.jobs = Jobs(self.storage, pool=pool)
        self.models = ModelStore(self.storage)
        self.runs = Runs(self.storage)
        self.audit = AuditLog(self.storage)
        from .catalog import Catalog
        from .mlops_api import Schedules

        self.schedules = Schedules(self.storage)
        self.catalog = Catalog(self.storage)
        self.runs.on_finish = lambda run: self.catalog.note(
            "run.finished", runId=run["id"], capability=run["capability"], status=run["status"], source=run.get("source"),
            actor=run.get("actor"), tags=run.get("tags") or None,
            datasetId=(run.get("dataset") or {}).get("id"), modelId=run.get("modelId"))


class Engine:
    """All tenants on one storage: each gets an EngineState over its own prefix, sharing one job pool."""

    def __init__(self, storage_uri: str | None = None) -> None:
        self.base = make_storage(storage_uri)
        self.root = EngineState(self.base)
        self.pool = self.root.jobs.pool
        self.seen = LastSeen(self.base)
        self._tenants: dict[str, EngineState] = {}
        self._lock = threading.Lock()
        self._last_purge = 0.0

    def get(self, tenant: str | None) -> EngineState:
        if not tenant:
            return self.root
        with self._lock:
            st = self._tenants.get(tenant)
            if st is None:
                st = self._tenants[tenant] = EngineState(PrefixedStorage(self.base, f"{TENANT_ROOT}/{tenant}"), self.pool, tenant)
            return st

    def tenants(self) -> list[str]:
        """Every tenant that has stored anything, from the activity index."""
        return sorted(self.seen.all())

    def erase(self, tenant: str) -> int:
        """Deletes everything a tenant ever stored. Returns the number of files removed."""
        st = self.get(tenant)
        st.jobs.cancel_all()
        keys = self.base.list(f"{TENANT_ROOT}/{tenant}")
        for key in keys:
            self.base.delete(key)
        self.seen.forget(tenant)
        with self._lock:
            self._tenants.pop(tenant, None)
        return len(keys)

    def purge_inactive(self, now: float | None = None) -> list[str]:
        """Erases anonymous (`anon-…`) workspaces idle for longer than ENGINE_ANON_TTL_DAYS."""
        days = anon_ttl_days()
        if days <= 0:
            return []
        if now is None:  # the scheduler: at most once an hour
            if time.time() - self._last_purge < 3600:
                return []
            self._last_purge = time.time()
        cutoff = (now or time.time()) - days * 86400
        gone = [t for t, seen in self.seen.all().items() if t.startswith("anon-") and seen < cutoff]
        for t in gone:
            self.erase(t)
            log.info("erased inactive anonymous workspace %s", t)
        return gone


class _CurrentState:
    """`state` is the current request's tenant: every `state.x` looks it up afresh."""

    def __getattr__(self, name: str):
        return getattr(engine.get(current_tenant()), name)


engine = Engine()
state = _CurrentState()


def configure(storage_uri: str | None = None) -> Engine:
    """Points the engine at a storage location (tests use a temporary folder)."""
    global engine
    engine = Engine(storage_uri)
    return engine


def load_capabilities() -> None:
    """Imports every module in engine/capabilities so they register themselves."""
    from . import capabilities

    for mod in pkgutil.iter_modules(capabilities.__path__):
        importlib.import_module(f"{capabilities.__name__}.{mod.name}")


MAX_UPLOAD_BYTES = int(float(os.environ.get("ENGINE_MAX_UPLOAD_MB", "2048")) * 1024 * 1024)
OPEN_PATHS = {"/", "/health"}


class TokenMiddleware(BaseHTTPMiddleware):
    """When ENGINE_TOKEN is set, every request except the health check must carry it.

    The studio's server sends it in `X-Engine-Token`; browsers never see it.
    """

    async def dispatch(self, request: Request, call_next):
        token = os.environ.get("ENGINE_TOKEN")
        if request.scope.get("engine.workspace_key"):
            # A workspace key (a notebook kernel) already proved which workspace it may use.
            if (request.method, request.url.path) in WORKSPACE_TOKEN_DENIED or not request.url.path.startswith("/v2"):
                return JSONResponse({"detail": "A workspace key can't do that.", "code": "forbidden"}, status_code=403)
            return await call_next(request)
        if token and request.url.path not in OPEN_PATHS and request.method != "OPTIONS":
            sent = request.headers.get("x-engine-token", "")
            if not hmac.compare_digest(sent.encode(), token.encode()):
                return JSONResponse({"detail": "Missing or wrong engine token.", "code": "unauthorized"}, status_code=401)
        return await call_next(request)


class TenantMiddleware:
    """Reads X-Engine-Tenant and runs the request as that tenant (pure ASGI, so the
    context variable reaches the endpoint, its threadpool and any job it starts)."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        raw = headers.get(TENANT_HEADER)
        path = scope.get("path", "")
        wkey = headers.get(WORKSPACE_TOKEN_HEADER)
        if wkey:
            keyed = verify_workspace_token(os.environ.get("ENGINE_WORKSPACE_KEY"), wkey.strip())
            if not keyed or (raw and raw.strip() != keyed):
                return await JSONResponse({"detail": "The workspace key is missing, expired or for another workspace.", "code": "unauthorized"},
                                          status_code=401)(scope, receive, send)
            scope["engine.workspace_key"] = True
            raw = keyed
        try:
            tenant = valid_tenant(raw.strip() if raw else None)
        except EngineError as err:
            return await JSONResponse({"detail": err.message, "code": err.code}, status_code=err.status)(scope, receive, send)
        if tenant is None and require_tenant() and path.startswith("/v2") and path not in TENANT_FREE_PATHS \
                and not path.startswith("/v2/owner/") \
                and scope.get("method") != "OPTIONS":
            return await JSONResponse({"detail": "This engine keeps every workspace separate: send X-Engine-Tenant.",
                                       "code": "tenant_required"}, status_code=400)(scope, receive, send)
        if tenant and path.startswith("/v2"):
            engine.seen.touch(tenant)
        with tenant_scope(tenant):
            return await self.app(scope, receive, send)


class AuditMiddleware(BaseHTTPMiddleware):
    """Records who called what, when, how it went and how long it took (never bodies or tokens)."""

    async def dispatch(self, request: Request, call_next):
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            # Checks for news (the live channel asks about once a second) aren't actions worth auditing.
            quiet = (request.method == "GET" and request.url.path in ("/v2/audit", "/v2/catalog/changes")) or request.url.path.startswith("/v2/owner/")
            if request.url.path.startswith("/v2") and request.method != "OPTIONS" and not quiet:
                try:
                    state.audit.record({"method": request.method, "path": request.url.path, "status": status,
                                        "ms": round((time.perf_counter() - started) * 1000, 1),
                                        "actor": request.headers.get("x-engine-user") or None,
                                        "client": request.client.host if request.client else None})
                except Exception:  # noqa: BLE001 - auditing must never break a request
                    log.exception("audit write failed")


def engine_error_response(_: Request, err: EngineError) -> JSONResponse:
    return JSONResponse({"detail": err.message, "code": err.code}, status_code=err.status)


def unexpected_error_response(request: Request, err: Exception) -> JSONResponse:
    """An engine bug: kept, with its stack, for the owner's Errors page; the caller gets a plain 500."""
    from .owner import record_engine_error
    log.exception("unexpected error on %s %s", request.method, request.url.path)
    record_engine_error(f"{type(err).__name__}: {err}", path=f"{request.method} {request.url.path}", tenant=current_tenant(), exc=err,
                        version=ENGINE_VERSION)
    return JSONResponse({"detail": "The engine hit an unexpected error; it has been recorded.", "code": "internal"}, status_code=500)


router = APIRouter(prefix="/v2", tags=["engine v2"])


@router.get("/info")
def info() -> dict[str, Any]:
    return {
        "engineVersion": ENGINE_VERSION, "libraries": library_versions(), "storage": state.storage.kind,
        "capabilities": len(REGISTRY), "areas": sorted({c.area for c in REGISTRY.values()}),
        "maxUploadMb": round(MAX_UPLOAD_BYTES / 1024 / 1024),
        "tenant": current_tenant(), "tenantRequired": require_tenant(),
    }


@router.get("/capabilities")
def capabilities(area: str | None = None) -> list[dict[str, Any]]:
    caps = [c for c in REGISTRY.values() if not area or c.area == area]
    return [c.describe() for c in sorted(caps, key=lambda c: (c.area, c.name))]


@router.get("/text-models")
def text_models() -> list[dict[str, Any]]:
    """The pinned pretrained text models, whether each is installed, and its licence."""
    from .text_models import describe

    return describe()


# ---- datasets ----
class RowsUpload(BaseModel):
    name: str = Field("dataset", max_length=200)
    rows: list[dict[str, Any]]


@router.post("/datasets/upload")
async def upload_dataset(file: UploadFile = File(...), name: str | None = Form(None)) -> dict[str, Any]:
    suffix = os.path.splitext(file.filename or "")[1] or ".csv"
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    size = 0
    try:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise EngineError(f"The file is larger than the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.", 413, "too_large")
            tmp.write(chunk)
        tmp.close()
        return state.datasets.ingest_file(tmp.name, file.filename or f"upload{suffix}", name)
    finally:
        tmp.close()
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)


BI_EXT = {".twbx", ".twb", ".hyper", ".pbix"}


@router.post("/files/upload")
async def upload_file(file: UploadFile = File(...)) -> dict[str, Any]:
    """Keeps a workbook file (Tableau .twbx/.twb/.hyper, Power BI .pbix) for connect.bi to read."""
    filename = os.path.basename(file.filename or "")
    ext = os.path.splitext(filename)[1].lower()
    if ext not in BI_EXT:
        raise EngineError("Upload a .twbx, .twb, .hyper or .pbix file here; data files go to /datasets/upload.")
    safe = re.sub(r"[^\w.\- ]+", "_", filename)[:150] or f"workbook{ext}"
    file_id = "file_" + uuid.uuid4().hex[:20]
    tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
    size = 0
    try:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise EngineError(f"The file is larger than the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.", 413, "too_large")
            tmp.write(chunk)
        tmp.close()
        state.storage.put_file(f"files/{file_id}/{safe}", tmp.name)
        return {"file_id": file_id, "filename": safe, "bytes": size}
    finally:
        tmp.close()
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)


@router.post("/datasets")
def upload_rows(body: RowsUpload) -> dict[str, Any]:
    return state.datasets.ingest_rows(body.rows, body.name)


@router.get("/datasets")
def list_datasets() -> list[dict[str, Any]]:
    return state.datasets.list()


@router.get("/datasets/{ds_id}")
def dataset_meta(ds_id: str) -> dict[str, Any]:
    return state.datasets.meta(ds_id)


@router.delete("/datasets/{ds_id}")
def delete_dataset(ds_id: str) -> dict[str, Any]:
    state.datasets.delete(ds_id)
    return {"deleted": ds_id}


@router.get("/datasets/{ds_id}/preview")
def preview(ds_id: str, limit: int = 50) -> dict[str, Any]:
    from .core import records

    df = state.datasets.frame(ds_id, limit=max(1, min(limit, 1000)))
    return {"columns": [str(c) for c in df.columns], "rows": records(df)}


class QueryBody(BaseModel):
    sql: str = Field(..., max_length=20000)
    limit: int = Field(1000, ge=1, le=10000)


@router.post("/datasets/{ds_id}/query")
def query(ds_id: str, body: QueryBody) -> dict[str, Any]:
    return state.datasets.query(ds_id, body.sql, body.limit)


# ---- runs ----
class RunBody(BaseModel):
    dataset_id: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    seed: int = Field(42, ge=0, le=2**31 - 1)
    mode: Literal["auto", "sync", "job"] = "auto"
    use_cache: bool = True
    experiment: str | None = Field(None, max_length=120, description="Group this run with others for comparison.")
    tags: list[str] = Field(default_factory=list, max_length=20)


@router.post("/run/{name}")
def run(name: str, body: RunBody, request: Request) -> dict[str, Any]:
    cap = get(name)
    params = parse_params(cap, body.params)
    dataset = state.datasets.meta(body.dataset_id) if body.dataset_id else None
    if cap.needs_dataset and not dataset:
        raise EngineError(f"{cap.title} needs a dataset: send dataset_id.")
    key = cache_key(cap, dataset, params, body.seed)
    use_cache = body.use_cache and cap.cacheable
    # Runs from a notebook kernel arrive with a workspace key: the studio shows them as the notebook's.
    source = "notebook" if request.scope.get("engine.workspace_key") else "api"
    run_record = state.runs.start(cap.name, dataset, params.model_dump(), body.seed, body.experiment, body.tags,
                                  source=source, actor=request.headers.get("x-engine-user"))
    if use_cache:
        hit = state.jobs.cached(key)
        if hit is not None:
            state.runs.finish(run_record, hit, cached=True)
            return {"status": "done", "cached": True, "result": hit, "runId": run_record["id"]}
    as_job = body.mode == "job" or (body.mode == "auto" and cap.heavy)
    runs = state.runs

    def work(progress=None, cancelled=None) -> dict[str, Any]:
        ctx = Context(state.datasets, dataset, body.seed, progress, cancelled, models=state.models)
        try:
            result = execute(cap, ctx, params)
        except EngineError as err:
            runs.finish(run_record, error=err.message)
            raise
        except Exception as err:
            runs.finish(run_record, error=f"Unexpected error: {err}")
            raise
        runs.finish(run_record, result, job_id=run_record.get("jobId"))
        return result

    if as_job:
        job = state.jobs.submit(cap.name, cap.title, work, key if cap.cacheable else None)
        run_record["jobId"] = job["id"]
        state.runs.save(run_record)
        return {"status": "queued", "job": job, "runId": run_record["id"]}
    result = work()
    if cap.cacheable:
        state.jobs.remember(key, result)
    return {"status": "done", "cached": False, "result": result, "runId": run_record["id"]}


# ---- the caller's workspace ----
@router.get("/tenant")
def tenant_info() -> dict[str, Any]:
    """The current workspace: what it holds and how much of its storage quota is used."""
    st = state
    quota = st.datasets.quota_bytes
    used = st.datasets.used_bytes()
    return {"tenant": current_tenant(), "datasets": len(st.datasets.list()), "models": len(st.models.list()),
            "runs": sum(1 for k in st.storage.list("runs") if k.endswith("/run.json")), "schedules": len(st.schedules.list()), "bytesUsed": used,
            "bytesQuota": quota, "anonymousRetentionDays": anon_ttl_days() if (current_tenant() or "").startswith("anon-") else None}


@router.delete("/tenant")
def erase_tenant() -> dict[str, Any]:
    """Erases everything this workspace stored: datasets, models, runs, results, schedules and its audit log.
    Cannot be undone. Refused for the shared legacy space (no X-Engine-Tenant)."""
    tenant = current_tenant()
    if not tenant:
        raise EngineError("Name the workspace to erase with X-Engine-Tenant.", 400, "tenant_required")
    removed = engine.erase(tenant)
    engine.base.delete(f"schedule-index/{tenant}")
    log.info("erased workspace %s (%d files)", tenant, removed)
    return {"erased": tenant, "files": removed}


# ---- the person's profile: an age check and an optional phone number ----
MIN_AGE = 13
PROFILE_KEY = "profile/profile.json"


class ProfileBody(BaseModel):
    birth_date: str | None = Field(None, pattern=r"^\d{4}-\d{2}-\d{2}$", description="YYYY-MM-DD. Used only to check the age; only the year is kept.")
    phone: str | None = Field(None, max_length=40, description="Optional phone number, with the country code.")
    skipped: bool = Field(False, description="The person chose 'Not now': nothing is asked again until they open it.")


def _age(born: Any, today: Any) -> int:
    return today.year - born.year - ((today.month, today.day) < (born.month, born.day))


def _phone(raw: str | None) -> str | None:
    if raw is None or not raw.strip():
        return None
    digits = re.sub(r"[\s().-]", "", raw.strip())
    if not re.fullmatch(r"\+?\d{7,15}", digits):
        raise EngineError("That doesn't look like a phone number. Use digits, with the country code (for example +44 20 7946 0958).", 400, "bad_phone")
    return "+" + digits[2:] if digits.startswith("00") else digits


def _read_profile() -> dict[str, Any]:
    st = state
    if not st.storage.exists(PROFILE_KEY):
        return {}
    try:
        return json.loads(st.storage.get(PROFILE_KEY))
    except ValueError:
        return {}


@router.get("/tenant/profile")
def get_profile() -> dict[str, Any]:
    """What this workspace's person told the studio: whether they are old enough, their birth year, an optional phone
    number, and whether they've answered (or skipped) the question. The full date of birth is never kept."""
    p = _read_profile()
    return {"ageConfirmed": p.get("ageConfirmed"), "birthYear": p.get("birthYear"), "phone": p.get("phone"),
            "answeredAt": p.get("answeredAt"), "skipped": bool(p.get("skipped")), "minAge": MIN_AGE}


@router.put("/tenant/profile")
def save_profile(body: ProfileBody) -> dict[str, Any]:
    """Saves the answers. A date of birth is checked against the minimum age, then only its year is kept."""
    import datetime as _dt
    if not current_tenant():
        raise EngineError("Name the workspace with X-Engine-Tenant.", 400, "tenant_required")
    p = _read_profile()
    now = time.time()
    if body.skipped and body.birth_date is None and body.phone is None:
        p.update({"skipped": True, "answeredAt": p.get("answeredAt") or now})
    else:
        if body.birth_date is not None:
            try:
                born = _dt.date.fromisoformat(body.birth_date)
            except ValueError as err:
                raise EngineError("That date doesn't exist. Check the day, month and year.", 400, "bad_date") from err
            today = _dt.date.today()
            age = _age(born, today)
            if born > today or age > 120:
                raise EngineError("That date of birth doesn't look right. Check the year.", 400, "bad_date")
            p.update({"ageConfirmed": age >= MIN_AGE, "birthYear": born.year})
        if body.phone is not None:
            p["phone"] = _phone(body.phone)
        p.update({"skipped": False, "answeredAt": now})
    state.storage.put(PROFILE_KEY, json.dumps(p).encode())
    return get_profile()


# ---- the workspace catalog: one record shared by the studio, notebooks and agents ----
class VersionBody(BaseModel):
    dataset_id: str = Field(..., pattern=r"^ds_[0-9a-f]{24}$", description="The engine dataset holding this version's data.")
    base: int | None = Field(None, ge=0, description="The version this was built from (null for a new name). Refused if the head has moved.")
    label: str = Field("", max_length=200, description="What changed, in plain words.")
    surface: Literal["studio", "notebook", "agent", "api", "schedule"] = "api"
    origin: str | None = Field(None, max_length=80, description="The screen that made it, so it can ignore its own changes.")
    operation: dict[str, Any] | None = None
    code: str | None = Field(None, max_length=20000, description="The equivalent SQL, Python or R.")
    code_language: Literal["sql", "python", "r"] | None = Field(None, description="The language of `code`.")
    inputs: dict[str, int] = Field(default_factory=dict, description="Other tables (name → version) this version was made from.")
    client_ref: str | None = Field(None, max_length=80)
    force: bool = Field(False, description="Replace even if the head moved (logged).")


class HeadBody(BaseModel):
    version: int = Field(..., ge=1)
    base: int | None = Field(None, ge=0)
    reason: str = Field("Switched version", max_length=200)
    surface: Literal["studio", "notebook", "agent", "api", "schedule"] = "api"
    origin: str | None = Field(None, max_length=80)
    force: bool = False


@router.get("/catalog")
def catalog() -> dict[str, Any]:
    """Every named dataset with its versions and head, and the latest activity number."""
    return state.catalog.snapshot()


@router.get("/catalog/datasets/{name}")
def catalog_dataset(name: str, version: int | None = None) -> dict[str, Any]:
    """One named dataset; with `version`, that version's full record (operation and code included)."""
    if version is not None:
        return state.catalog.resolve(name, version)
    return state.catalog.dataset(name)


@router.get("/catalog/datasets/{name}/data")
def catalog_dataset_data(name: str, version: int | None = None, format: Literal["parquet", "csv"] = "parquet"):
    """The whole table, as Parquet (Python) or CSV (R), for notebook kernels. The version is in X-Catalog-Version."""
    from fastapi.responses import FileResponse, Response

    rec = state.catalog.resolve(name, version)
    path = state.datasets.path(rec["datasetId"])
    head = {"X-Catalog-Version": str(rec["version"]), "X-Catalog-Name": name}
    if format == "parquet":
        return FileResponse(path, media_type="application/vnd.apache.parquet", filename=f"{name}.parquet", headers=head)
    import duckdb

    from .datasets import _lit

    tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False).name
    try:
        con = duckdb.connect()
        con.execute(f"COPY (SELECT * FROM read_parquet({_lit(path)})) TO {_lit(tmp)} (FORMAT csv, HEADER true)")
        con.close()
        with open(tmp, "rb") as f:
            data = f.read()
    finally:
        os.unlink(tmp)
    return Response(data, media_type="text/csv", headers={**head, "Content-Disposition": f'attachment; filename="{name}.csv"'})


@router.post("/catalog/datasets/{name}/versions")
def catalog_add_version(name: str, body: VersionBody, request: Request) -> dict[str, Any]:
    meta = state.datasets.meta(body.dataset_id)  # must be this workspace's data
    return state.catalog.add_version(
        name, body.dataset_id, body.base, label=body.label, surface=body.surface, actor=request.headers.get("x-engine-user"),
        origin=body.origin, operation=body.operation, code=body.code, client_ref=body.client_ref, rows=meta.get("rows"),
        columns=meta.get("columns"), force=body.force, code_language=body.code_language, inputs=body.inputs)


@router.get("/catalog/datasets/{name}/history")
def catalog_history(name: str, after: int | None = Query(None, alias="from", ge=1), to: int | None = Query(None, ge=1)) -> dict[str, Any]:
    """What changed between two versions (`from` → `to`, default the current one): each step with where it was
    made, by whom, its operation and its code, and any versions that were undone on the way."""
    return state.catalog.history(name, after, to)


@router.post("/catalog/datasets/{name}/head")
def catalog_set_head(name: str, body: HeadBody, request: Request) -> dict[str, Any]:
    return state.catalog.set_head(name, body.version, body.base, surface=body.surface, actor=request.headers.get("x-engine-user"),
                                  origin=body.origin, reason=body.reason, force=body.force)


@router.get("/catalog/changes")
def catalog_changes(after: int = 0, wait: float = 0) -> dict[str, Any]:
    """Activity after `after`. With `wait` (seconds, at most 55), waits for the next change: live updates."""
    return state.catalog.changes(after=max(0, after), wait=wait)


# ---- notebook SQL over the catalog: every named dataset is a table ----
class CatalogQueryBody(BaseModel):
    sql: str = Field(..., max_length=100_000)
    limit: int = Field(1000, ge=1, le=10_000)
    versions: dict[str, int] = Field(default_factory=dict, description="Pin tables to versions, e.g. {\"sales\": 4}; others use the current version.")
    save_as: str | None = Field(None, max_length=64, description="Also save the full result as a new version of this named dataset.")
    save_base: int | None = Field(None, ge=0, description="The version of save_as this builds on (null for a new name).")
    save_label: str | None = Field(None, max_length=200)
    origin: str | None = Field(None, max_length=80)
    force: bool = False


@router.post("/catalog/query")
def catalog_query(body: CatalogQueryBody, request: Request) -> dict[str, Any]:
    """A read-only DuckDB query where each named dataset in the workspace is a table (at its current version,
    or a pinned one). Reports which versions it read. With `save_as`, the full result also becomes a new
    version of that dataset, recorded as made in a notebook with this SQL."""
    import re as _re

    import duckdb

    from .datasets import _BLOCKED_SQL, _lit

    text = body.sql.strip().rstrip(";").strip()
    if not text:
        raise EngineError("Write a query, for example: SELECT * FROM sales LIMIT 10")
    if ";" in text or _BLOCKED_SQL.search(text):
        raise EngineError("Notebook SQL is read-only: one SELECT (or WITH … SELECT) query at a time.", 400, "read_only")
    try:
        stmts = duckdb.extract_statements(text)
    except duckdb.Error as err:
        raise EngineError(f"The query has an error: {err}", 400, "sql_error") from err
    if len(stmts) != 1 or stmts[0].type != duckdb.StatementType.SELECT:
        raise EngineError("Notebook SQL is read-only: one SELECT (or WITH … SELECT) query at a time.", 400, "read_only")
    snap = state.catalog.state()["datasets"]
    used: dict[str, int] = {}
    con = duckdb.connect()
    started = time.perf_counter()
    try:
        for name in snap:
            if _re.search(rf"(?<![A-Za-z0-9_]){_re.escape(name)}(?![A-Za-z0-9_])", text, _re.IGNORECASE):
                rec = state.catalog.resolve(name, body.versions.get(name))
                path = state.datasets.path(rec["datasetId"])
                con.execute(f'CREATE VIEW "{name}" AS SELECT * FROM read_parquet({_lit(path)})')
                used[name] = rec["version"]
        cap = body.limit
        try:
            rel = con.sql(f"SELECT * FROM ({text}) AS q LIMIT {cap + 1}")
            df = rel.df()
            types = [str(t) for t in rel.types]
        except duckdb.Error as err:
            missing = _re.search(r"Table with name (\w+) does not exist", str(err))
            hint = f" There is no table named “{missing.group(1)}” in this project." if missing else ""
            raise EngineError(f"The query has an error: {str(err).splitlines()[0]}{hint}", 400, "sql_error") from err
        ms = round((time.perf_counter() - started) * 1000, 1)
        from .core import records

        out: dict[str, Any] = {"columns": [str(c) for c in df.columns], "types": types, "rows": records(df, cap),
                               "truncated": len(df) > cap, "read": used, "ms": ms, "where": "cloud"}
        if body.save_as:
            from .catalog import valid_name

            valid_name(body.save_as)
            tmp = tempfile.NamedTemporaryFile(suffix=".parquet", delete=False).name
            try:
                con.execute(f"COPY ({text}) TO {_lit(tmp)} (FORMAT parquet, COMPRESSION zstd)")
            except duckdb.Error as err:
                os.unlink(tmp)
                raise EngineError(f"Couldn't save the result: {err}", 400, "sql_error") from err
            meta = state.datasets._register(tmp, body.save_as, {"kind": "notebook-sql", "sql": text[:2000], "read": used})
            v = state.catalog.add_version(
                body.save_as, meta["id"], body.save_base, label=body.save_label or "Saved from a notebook query",
                surface="notebook", actor=request.headers.get("x-engine-user"), origin=body.origin, code=text, rows=meta.get("rows"),
                columns=meta.get("columns"), force=body.force, code_language="sql", inputs=used)
            out["saved"] = {"name": body.save_as, "version": v["version"], "datasetId": meta["id"], "rows": meta.get("rows")}
        return out
    finally:
        con.close()


class RefreshBody(BaseModel):
    base: int | None = Field(None, ge=1, description="The version being refreshed; refused if the table moved on since.")
    origin: str | None = Field(None, max_length=80)


@router.post("/catalog/datasets/{name}/refresh")
def catalog_refresh(name: str, body: RefreshBody, request: Request) -> dict[str, Any]:
    """Makes a table again from the latest versions of the tables it was made from, by re-running the
    SQL that made it. Only for tables made by SQL; a table made in a notebook cell is updated by
    re-running that notebook."""
    d = state.catalog.dataset(name)
    cur = d["current"] or {}
    rec = state.catalog.resolve(name, cur.get("version"))
    if rec.get("codeLanguage") != "sql" or not rec.get("code"):
        raise EngineError(f"“{name}” wasn't made by SQL, so the engine can't make it again by itself.", 400, "not_refreshable")
    base = body.base or d["head"]
    if base != d["head"]:
        raise EngineError(f"“{name}” changed since your version {base}: it is now at version {d['head']}.", 409, "version_conflict")
    heads = {k["name"]: k["head"] for k in state.catalog.snapshot()["datasets"]}
    moved = [f"{k} v{v} → v{heads[k]}" for k, v in sorted((rec.get("inputs") or {}).items()) if heads.get(k) not in (None, v)]
    q = CatalogQueryBody(sql=rec["code"], limit=1, save_as=name, save_base=base, origin=body.origin,
                         save_label=("Refreshed: " + ", ".join(moved)) if moved else "Refreshed")
    out = catalog_query(q, request)
    return {"name": name, **out["saved"], "read": out["read"], "label": q.save_label}


def _notebook_reads(nb: dict[str, Any]) -> list[dict[str, Any]]:
    """Each code cell's table reads as a notebook stored them (SQL: output.read minus pins;
    Jupyter: reads, counting a table the cell also saved at the version it saved)."""
    cells = []
    for c in nb.get("cells") or []:
        if not isinstance(c, dict) or c.get("cell_type") != "code":
            continue
        st = (c.get("metadata") or {}).get("studio") or {}
        reads: dict[str, int] = {}
        if isinstance(st.get("output"), dict):
            pins = st.get("pins") or {}
            reads = {k: v for k, v in (st["output"].get("read") or {}).items() if k not in pins}
        elif isinstance(st.get("reads"), dict):
            reads = dict(st["reads"])
            for w in st.get("writes") or []:
                if isinstance(w, dict) and w.get("name") in reads:
                    reads[w["name"]] = max(reads[w["name"]], int(w.get("version") or 0))
        reads = {k: int(v) for k, v in reads.items() if isinstance(k, str) and isinstance(v, int)}
        if reads:
            cells.append({"id": c.get("id"), "reads": reads})
    return cells


@router.get("/catalog/lineage")
def catalog_lineage() -> dict[str, Any]:
    """What every table was made from, and what is out of date: tables whose inputs moved on (directly or
    further up), models trained on an older version, and notebook cells that read an older version."""
    import json as _json

    notebooks = []
    for key in state.storage.list("notebooks"):
        if key.endswith(".json"):
            try:
                rec = _json.loads(state.storage.get(key))
            except (FileNotFoundError, ValueError):
                continue
            nb = rec.get("notebook") or {}
            notebooks.append({"id": rec.get("id"), "name": rec.get("name"), "language": rec.get("language") or _nb_language(nb),
                              "cells": _notebook_reads(nb)})
    dashboards = []
    for key in state.storage.list("projects"):
        if key.endswith(".json"):
            try:
                rec = _json.loads(state.storage.get(key))
            except (FileNotFoundError, ValueError):
                continue
            proj = rec.get("project") or {}
            dashboards.append({"table": rec.get("name"), "pins": [{"id": p.get("id"), "title": p.get("title"), "tableVersion": p.get("tableVersion")}
                                                                 for p in proj.get("pins") or [] if isinstance(p, dict)],
                               "dashboards": [{"id": d.get("id"), "name": d.get("name"), "tableVersion": d.get("tableVersion")}
                                              for d in proj.get("dashboards") or [] if isinstance(d, dict)]})
    return state.catalog.lineage(models=state.models.list(), notebooks=notebooks, dashboards=dashboards)


# ---- notebooks, stored per workspace (Jupyter format, revision-checked) ----
NB_ID = re.compile(r"^nb_[0-9a-f]{16}$")
NB_MAX_BYTES = 5 * 1024 * 1024


class NotebookBody(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    notebook: dict[str, Any] = Field(..., description="The notebook in Jupyter (nbformat 4) JSON.")
    base_revision: int | None = Field(None, ge=0, description="The revision this edit builds on; refused if someone saved since.")
    origin: str | None = Field(None, max_length=80)


def _nb_key(nb_id: str) -> str:
    if not NB_ID.fullmatch(nb_id or ""):
        raise EngineError("That isn't a notebook id.", 404, "not_found")
    return f"notebooks/{nb_id}.json"


def _nb_check(nb: dict[str, Any]) -> bytes:
    import json as _json

    if nb.get("nbformat") != 4 or not isinstance(nb.get("cells"), list):
        raise EngineError("A notebook must be Jupyter nbformat 4 JSON with a cells list.", 422, "bad_notebook")
    raw = _json.dumps(nb).encode()
    if len(raw) > NB_MAX_BYTES:
        raise EngineError("The notebook is larger than 5 MB; clear large outputs and try again.", 413, "too_large")
    return raw


def _nb_language(nb: dict[str, Any]) -> str:
    """sql, python or r, from the notebook's kernel (notebooks without one are SQL notebooks)."""
    meta = nb.get("metadata") or {}
    lang = str((meta.get("kernelspec") or {}).get("language") or (meta.get("language_info") or {}).get("name") or "sql").lower()
    return lang if lang in ("python", "r") else "sql"


NB_FIELDS = ("id", "name", "language", "revision", "updatedAt", "updatedBy", "cells")


@router.get("/notebooks")
def list_notebooks() -> list[dict[str, Any]]:
    import json as _json

    out = []
    for key in state.storage.list("notebooks"):
        if key.endswith(".json"):
            try:
                rec = _json.loads(state.storage.get(key))
                rec.setdefault("language", _nb_language(rec.get("notebook") or {}))
                out.append({k: rec[k] for k in NB_FIELDS if k in rec})
            except (FileNotFoundError, ValueError):
                continue
    return sorted(out, key=lambda r: r.get("updatedAt") or "", reverse=True)


@router.get("/notebooks/{nb_id}")
def get_notebook(nb_id: str) -> dict[str, Any]:
    import json as _json

    data, _ = state.storage.get_versioned(_nb_key(nb_id))
    if data is None:
        raise EngineError(f"Notebook {nb_id} wasn't found.", 404, "not_found")
    rec = _json.loads(data)
    rec.setdefault("language", _nb_language(rec.get("notebook") or {}))
    return rec


@router.post("/notebooks")
def create_notebook(body: NotebookBody, request: Request) -> dict[str, Any]:
    return _save_notebook("nb_" + uuid.uuid4().hex[:16], body, request, create=True)


@router.put("/notebooks/{nb_id}")
def save_notebook(nb_id: str, body: NotebookBody, request: Request) -> dict[str, Any]:
    return _save_notebook(nb_id, body, request, create=False)


def _save_notebook(nb_id: str, body: NotebookBody, request: Request, create: bool) -> dict[str, Any]:
    import json as _json

    from .core import now_iso

    key = _nb_key(nb_id)
    _nb_check(body.notebook)
    data, token = state.storage.get_versioned(key)
    current = _json.loads(data) if data else None
    if create and current:
        raise EngineError("That notebook already exists.", 409, "exists")
    if not create and current is None:
        raise EngineError(f"Notebook {nb_id} wasn't found.", 404, "not_found")
    revision = (current or {}).get("revision", 0)
    if not create and body.base_revision != revision:
        raise EngineError(f"This notebook was saved somewhere else since (now revision {revision}). Reload it first.", 409,
                          "notebook_conflict")
    rec = {"id": nb_id, "name": body.name, "language": _nb_language(body.notebook), "revision": revision + 1, "updatedAt": now_iso(),
           "updatedBy": request.headers.get("x-engine-user"), "cells": len(body.notebook.get("cells", [])), "notebook": body.notebook}
    if not state.storage.put_if(key, _json.dumps(rec).encode(), token):
        raise EngineError("This notebook was saved somewhere else at the same moment. Reload it first.", 409, "notebook_conflict")
    state.catalog.note("notebook.saved", notebookId=nb_id, name=body.name, revision=rec["revision"], origin=body.origin,
                       actor=rec["updatedBy"])
    return {k: rec[k] for k in NB_FIELDS}


@router.delete("/notebooks/{nb_id}")
def delete_notebook(nb_id: str) -> dict[str, Any]:
    key = _nb_key(nb_id)
    if not state.storage.exists(key):
        raise EngineError(f"Notebook {nb_id} wasn't found.", 404, "not_found")
    state.storage.delete(key)
    state.catalog.note("notebook.deleted", notebookId=nb_id)
    return {"deleted": nb_id}


# ---- projects: the studio's work around a table (dashboards, pins, analysis history) ----
PROJECT_MAX_BYTES = 8 * 1024 * 1024


class ProjectBody(BaseModel):
    project: dict[str, Any] = Field(..., description="The studio's work on this table: {pins, dashboards, runs}, each a list of items with an id.")
    base_revision: int | None = Field(None, ge=0, description="The revision this builds on; refused if someone saved since.")
    origin: str | None = Field(None, max_length=80)


def _project_key(name: str) -> str:
    from .catalog import valid_name

    return f"projects/{valid_name(name)}.json"


@router.get("/projects")
def list_projects() -> list[dict[str, Any]]:
    """Every table's saved studio work: revision, when, by whom, and how many items of each kind."""
    import json as _json

    out = []
    for key in state.storage.list("projects"):
        if key.endswith(".json"):
            try:
                rec = _json.loads(state.storage.get(key))
            except (FileNotFoundError, ValueError):
                continue
            proj = rec.get("project") or {}
            out.append({"name": rec.get("name"), "revision": rec.get("revision"), "updatedAt": rec.get("updatedAt"),
                        "updatedBy": rec.get("updatedBy"), **{k: len(proj.get(k) or []) for k in ("pins", "dashboards", "runs")}})
    return sorted(out, key=lambda r: r.get("updatedAt") or "", reverse=True)


@router.get("/projects/{name}")
def get_project(name: str) -> dict[str, Any]:
    import json as _json

    data, _ = state.storage.get_versioned(_project_key(name))
    if data is None:
        return {"name": name, "revision": 0, "project": {}}
    return _json.loads(data)


@router.put("/projects/{name}")
def save_project(name: str, body: ProjectBody, request: Request) -> dict[str, Any]:
    """Saves the studio's work on a table. Revision-checked like notebooks: a save that doesn't build on the
    latest revision is refused (409 project_conflict), so the studio merges and saves again."""
    import json as _json

    from .core import now_iso

    key = _project_key(name)
    raw = _json.dumps(body.project).encode()
    if len(raw) > PROJECT_MAX_BYTES:
        raise EngineError("The project is larger than 8 MB; remove some pinned results or old analyses.", 413, "too_large")
    data, token = state.storage.get_versioned(key)
    revision = (_json.loads(data) if data else {}).get("revision", 0)
    if (body.base_revision or 0) != revision:
        raise EngineError(f"This project was saved somewhere else since (now revision {revision}).", 409, "project_conflict")
    rec = {"name": name, "revision": revision + 1, "updatedAt": now_iso(), "updatedBy": request.headers.get("x-engine-user"),
           "project": body.project}
    if not state.storage.put_if(key, _json.dumps(rec).encode(), token):
        raise EngineError("This project was saved somewhere else at the same moment.", 409, "project_conflict")
    state.catalog.note("project.saved", name=name, revision=rec["revision"], origin=body.origin, actor=rec["updatedBy"])
    return {k: rec[k] for k in ("name", "revision", "updatedAt", "updatedBy")}


# ---- jobs ----
@router.get("/jobs")
def list_jobs(limit: int = 50) -> list[dict[str, Any]]:
    return state.jobs.list(max(1, min(limit, 200)))


@router.get("/jobs/{job_id}")
def job(job_id: str) -> dict[str, Any]:
    return state.jobs.get(job_id)


@router.get("/jobs/{job_id}/result")
def job_result(job_id: str) -> dict[str, Any]:
    return state.jobs.result(job_id)


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict[str, Any]:
    return state.jobs.cancel(job_id)


class JsonLogFormatter(logging.Formatter):
    """One JSON object per line, with the `severity` field Cloud Logging reads."""

    def format(self, record: logging.LogRecord) -> str:
        import json

        entry = {"severity": record.levelname, "message": record.getMessage(), "logger": record.name,
                 "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S")}
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def configure_logging() -> None:
    """ENGINE_LOG_FORMAT=json gives structured logs (set on Cloud Run); otherwise plain text."""
    engine_log = logging.getLogger("engine")
    if engine_log.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter() if os.environ.get("ENGINE_LOG_FORMAT") == "json"
                         else logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    engine_log.addHandler(handler)
    engine_log.setLevel(os.environ.get("ENGINE_LOG_LEVEL", "INFO").upper())
    engine_log.propagate = False


_scheduler_stop = threading.Event()


def mount(app) -> None:
    """Adds the v2 API, the token check, auditing, error handling and the scheduler to the FastAPI app."""
    from .mlops_api import router as mlops_router
    from .mlops_api import scheduler_loop

    configure_logging()
    load_capabilities()
    log.info("engine %s ready: %d capabilities, storage %s", ENGINE_VERSION, len(REGISTRY), state.storage.kind)
    app.add_middleware(TokenMiddleware)
    app.add_middleware(AuditMiddleware)  # outside the token check, so rejected requests are recorded too
    app.add_middleware(TenantMiddleware)  # outermost, so the audit entry lands in the caller's own log
    app.add_exception_handler(EngineError, engine_error_response)
    app.add_exception_handler(Exception, unexpected_error_response)
    from . import owner
    owner.bind(engine.base)
    app.include_router(owner.router)
    app.include_router(router)
    app.include_router(mlops_router)
    if os.environ.get("ENGINE_SCHEDULER", "1") != "0":
        threading.Thread(target=scheduler_loop, args=(_scheduler_stop,), name="engine-scheduler", daemon=True).start()

