"""Downloading a data file from whatever web address someone pastes.

- Share links become download links: GitHub, Gist, GitLab, Bitbucket, Hugging Face, Google Sheets,
  Google Drive, Dropbox, OneDrive and SharePoint, Box (through Box's download route for the shared file).
- Redirects are followed by hand (up to 8), and every hop is checked against private addresses.
- The format comes from the chosen format, the file name the server sends, the address, the
  content type, and finally the bytes themselves. gzip and zip files are opened. A web page is
  read for its tables.
"""
from __future__ import annotations

import gzip
import io
import os
import re
import shutil
import tempfile
import time
import urllib.parse
import zipfile
from typing import Callable

import requests

UA = "DataScienceStudio/1.0 (+https://www.datasciencestudio.run.place)"
DATA_EXTS = (".csv", ".tsv", ".txt", ".json", ".jsonl", ".ndjson", ".parquet", ".xlsx", ".xls")


class FetchError(Exception):
    def __init__(self, message: str, status: int = 400, code: str = "bad_request"):
        super().__init__(message)
        self.status, self.code = status, code


def direct_link(url: str) -> str:
    """The download address for a share or page link; other addresses are returned unchanged."""
    u = url.strip()
    if u.startswith("//"):
        u = "https:" + u
    if not re.match(r"^[a-z][a-z0-9+.-]*://", u, re.I):
        u = "https://" + u
    p = urllib.parse.urlsplit(u)
    host = (p.hostname or "").lower()
    path = p.path
    q = urllib.parse.parse_qs(p.query)
    frag = p.fragment

    if host in ("github.com", "www.github.com"):
        m = re.match(r"^/([^/]+)/([^/]+)/(?:blob|raw)/(.+)$", path)
        if m:
            return f"https://raw.githubusercontent.com/{m[1]}/{m[2]}/{m[3]}"
    if host == "gist.github.com":
        m = re.match(r"^/([^/]+)/([0-9a-f]+)/?$", path)
        if m:
            return f"https://gist.githubusercontent.com/{m[1]}/{m[2]}/raw"
    if host in ("gitlab.com", "www.gitlab.com") and "/-/blob/" in path:
        return urllib.parse.urlunsplit((p.scheme, p.netloc, path.replace("/-/blob/", "/-/raw/", 1), p.query, ""))
    if host == "bitbucket.org":
        m = re.match(r"^/([^/]+)/([^/]+)/src/(.+)$", path)
        if m:
            return f"https://bitbucket.org/{m[1]}/{m[2]}/raw/{m[3]}"
    if host in ("huggingface.co", "www.huggingface.co") and "/blob/" in path:
        return urllib.parse.urlunsplit(("https", "huggingface.co", path.replace("/blob/", "/resolve/", 1), p.query, ""))
    if host == "docs.google.com" and path.startswith("/spreadsheets/"):
        m = re.match(r"^/spreadsheets/d/(e/)?([A-Za-z0-9_-]+)", path)
        if m:
            gid = (q.get("gid") or [None])[0] or (re.search(r"gid=(\d+)", frag) or [None, None])[1]
            if m[1]:  # published: /spreadsheets/d/e/<id>/pubhtml
                return f"https://docs.google.com/spreadsheets/d/e/{m[2]}/pub?output=csv" + (f"&gid={gid}" if gid else "")
            return f"https://docs.google.com/spreadsheets/d/{m[2]}/export?format=csv" + (f"&gid={gid}" if gid else "")
    if host == "drive.google.com":
        m = re.match(r"^/file/d/([A-Za-z0-9_-]+)", path)
        fid = m[1] if m else (q.get("id") or [None])[0]
        if fid:
            return f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
    if host.endswith("dropbox.com") and host != "dl.dropboxusercontent.com":
        q2 = {k: v for k, v in q.items() if k not in ("dl", "raw")}
        q2["dl"] = ["1"]
        return urllib.parse.urlunsplit(("https", p.netloc, path, urllib.parse.urlencode(q2, doseq=True), ""))
    if host == "1drv.ms":
        return u  # follows its redirect to onedrive.live.com, then gets download=1 there
    if host == "onedrive.live.com":
        if q.get("resid") and q.get("authkey"):  # older embed and redir links
            return "https://onedrive.live.com/download?" + urllib.parse.urlencode(
                {"resid": q["resid"][0], "authkey": q["authkey"][0]})
        if "download" not in q and not path.startswith(("/download", "/_layouts", "/_forms")):
            sep = "&" if p.query else ""
            return urllib.parse.urlunsplit((p.scheme, p.netloc, path, p.query + sep + "download=1", ""))
    if host.endswith(".sharepoint.com"):
        if "download" not in q:
            sep = "&" if p.query else ""
            return urllib.parse.urlunsplit((p.scheme, p.netloc, path, p.query + sep + "download=1", ""))
    return urllib.parse.urlunsplit((p.scheme, p.netloc, path, p.query, ""))


SIGN_IN = ("login.live.com", "login.microsoftonline.com", "accounts.google.com", "account.box.com")


def needs_sign_in(url: str) -> bool:
    """True when a redirect has landed on a sign-in page instead of the file."""
    p = urllib.parse.urlsplit(url)
    host, path = (p.hostname or "").lower(), p.path.lower()
    return host in SIGN_IN or "/_layouts/15/authenticate.aspx" in path or path.startswith("/_forms/") or \
        (host.endswith("dropbox.com") and path.startswith("/login"))


def box_share(url: str) -> str:
    """The shared name of a Box file link (app.box.com/s/<name>), else ''."""
    p = urllib.parse.urlsplit(url)
    m = re.match(r"^/s/([A-Za-z0-9]+)/?$", p.path)
    return m[1] if m and (p.hostname or "").lower().endswith("box.com") else ""


def _box_file(s: requests.Session, url: str) -> str:
    """Box's own download route for a shared file. Free Box accounts refuse /shared/static/ links,
    so the file's id is read from the share page and the download goes through Box's download route."""
    name = box_share(url)
    host = urllib.parse.urlsplit(url).netloc
    r = s.get(url, timeout=(10, 30), headers={"User-Agent": UA})
    page = r.text if r.status_code == 200 else ""
    r.close()
    files = set(re.findall(r'"typedID":"(f_\d+)"', page))
    if '"itemType":"folder"' in page and not files:
        raise FetchError("That Box link is a folder. Open the file inside it and share that link instead.", 400, "folder")
    if len(files) != 1:
        return f"https://{host}/shared/static/{name}"
    return (f"https://{host}/index.php?rm=box_download_shared_file&shared_name={name}"
            f"&file_id={files.pop()}")


DRIVE_HOSTS = {"dropbox.com": "Dropbox", "onedrive.live.com": "OneDrive", "1drv.ms": "OneDrive",
               "sharepoint.com": "OneDrive", "box.com": "Box", "google.com": "Google Drive"}


def drive_name(url: str) -> str:
    """'Dropbox', 'OneDrive', 'Box' or 'Google Drive' when the address is one of those, else ''."""
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    for end, name in DRIVE_HOSTS.items():
        if host == end or host.endswith("." + end):
            return "" if name == "Google Drive" and not host.startswith(("drive.", "docs.")) else name
    return ""


def _http_error(status: int, host: str) -> FetchError:
    if status in (401, 403):
        hint = " Kaggle files need a sign-in: download the file and upload it instead." if "kaggle" in host else \
            " Make the file public (anyone with the link can view) or upload it instead."
        return FetchError(f"The server refused the download (HTTP {status}): the file isn't public.{hint}", 400, "not_public")
    if status == 404:
        return FetchError("Nothing was found at that address (HTTP 404). Check the link.", 400, "not_found")
    if status == 429:
        return FetchError("The server is limiting downloads right now (HTTP 429). Try again in a minute.", 400, "rate_limited")
    return FetchError(f"The download failed (HTTP {status}).", 400, "http_error")


def download(url: str, max_bytes: int, check_host: Callable[[str], None], check: Callable[[], None] = lambda: None,
             session: requests.Session | None = None) -> tuple[str, str, str]:
    """Downloads to a temporary file. Returns (path, final url, content type + file name hint)."""
    s = session or requests.Session()
    current = direct_link(url)
    parts = urllib.parse.urlsplit(current)
    if (parts.hostname or "").lower() in ("github.com", "www.github.com", "gitlab.com") and re.search(r"/(-/)?tree/", parts.path):
        raise FetchError("That link is a folder. Open the file inside it and copy that link instead.", 400, "folder")
    for _ in range(9):
        parts = urllib.parse.urlsplit(current)
        if parts.scheme not in ("http", "https"):
            raise FetchError("Use an http(s) address.")
        if needs_sign_in(current):
            drive = drive_name(url) or "The site"
            raise FetchError(f"{drive} asks for a sign-in to open this file, so it isn't public. Share it with "
                             "\"anyone with the link\" or download it and upload it here.", 400, "not_public")
        check_host(parts.hostname or "")
        if box_share(current):
            current = _box_file(s, current)
            continue
        r = None
        for attempt in range(3):
            r = s.get(current, stream=True, timeout=(10, 120), allow_redirects=False,
                      headers={"User-Agent": UA, "Accept": "text/csv,application/json,application/octet-stream,*/*;q=0.8"})
            if r.status_code not in (429, 502, 503, 504) or attempt == 2:
                break
            wait = r.headers.get("retry-after", "")
            r.close()
            time.sleep(min(float(wait), 5.0) if wait.isdigit() else 1.5 * (attempt + 1))
        if r.is_redirect or r.status_code in (301, 302, 303, 307, 308):
            loc = r.headers.get("location")
            r.close()
            if not loc:
                raise FetchError("The address redirects without saying where.")
            nxt = direct_link(urllib.parse.urljoin(current, loc))
            current = nxt
            continue
        try:
            if r.status_code != 200:
                raise _http_error(r.status_code, (parts.hostname or "").lower())
            ctype = r.headers.get("content-type", "").split(";")[0].strip().lower()
            disp = r.headers.get("content-disposition", "")
            m = re.search(r"filename\*?=(?:UTF-8'')?\"?([^\";]+)", disp, re.I)
            fname = urllib.parse.unquote(m[1]) if m else ""
            tmp = tempfile.NamedTemporaryFile(delete=False)
            size = 0
            try:
                for chunk in r.iter_content(1 << 20):
                    size += len(chunk)
                    if size > max_bytes:
                        raise FetchError("The file is larger than the upload limit.", 413, "too_large")
                    tmp.write(chunk)
                    check()
            except BaseException:
                tmp.close()
                os.unlink(tmp.name)
                raise
            tmp.close()
            if size == 0:
                os.unlink(tmp.name)
                raise FetchError("The address returned an empty file.", 400, "empty")
            return tmp.name, current, f"{ctype}|{fname}"
        finally:
            r.close()
    raise FetchError("The address redirects too many times.", 400, "redirects")


_CTYPES = {
    "text/csv": ".csv", "application/csv": ".csv", "text/comma-separated-values": ".csv",
    "text/tab-separated-values": ".tsv", "application/json": ".json", "application/x-ndjson": ".jsonl",
    "application/jsonl": ".jsonl", "application/vnd.apache.parquet": ".parquet", "application/x-parquet": ".parquet",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx", "application/vnd.ms-excel": ".xls",
    "text/html": ".html", "application/xhtml+xml": ".html", "application/zip": ".zip", "application/gzip": ".gz",
    "application/x-gzip": ".gz",
}


def _ext_of(name: str) -> str:
    low = name.lower()
    for ext in DATA_EXTS + (".zip", ".gz", ".html", ".htm"):
        if low.endswith(ext):
            return ".html" if ext == ".htm" else ext
    return ""


def _sniff(path: str) -> str:
    with open(path, "rb") as f:
        head = f.read(65536)
    if head.startswith(b"PAR1"):
        return ".parquet"
    if head.startswith(b"\x1f\x8b"):
        return ".gz"
    if head.startswith(b"PK\x03\x04"):
        try:
            names = zipfile.ZipFile(path).namelist()
        except zipfile.BadZipFile:
            return ".zip"
        return ".xlsx" if any(n.startswith("xl/") for n in names) else ".zip"
    if head.startswith(b"\xd0\xcf\x11\xe0"):
        return ".xls"
    text = head.decode("utf-8", "ignore").lstrip("\ufeff \t\r\n")
    low = text[:2000].lower()
    if low.startswith(("<!doctype html", "<html")) or "<table" in low or ("<head" in low and "<body" in low):
        return ".html"
    if text.startswith(("{", "[")):
        lines = [ln for ln in text.splitlines()[:5] if ln.strip()]
        return ".jsonl" if len(lines) > 1 and all(ln.lstrip().startswith("{") and ln.rstrip().endswith("}") for ln in lines[:-1]) else ".json"
    first = text.splitlines()[0] if text else ""
    return ".tsv" if first.count("\t") > first.count(",") else ".csv"


def _unpack(path: str, kind: str) -> tuple[str, str]:
    """Opens a gzip or zip file; returns (new path, name of what was inside)."""
    if kind == ".gz":
        out = tempfile.NamedTemporaryFile(delete=False)
        with gzip.open(path, "rb") as g, out:
            shutil.copyfileobj(g, out)
        return out.name, ""
    with zipfile.ZipFile(path) as z:
        files = [i for i in z.infolist() if not i.is_dir() and not i.filename.startswith(("__MACOSX/", "."))
                 and not os.path.basename(i.filename).startswith(".")]
        data = [i for i in files if _ext_of(i.filename) in DATA_EXTS] or files
        if not data:
            raise FetchError("The zip file is empty.", 400, "empty")
        pick = max(data, key=lambda i: i.file_size)
        out = tempfile.NamedTemporaryFile(delete=False, suffix=_ext_of(pick.filename))
        with z.open(pick) as src, out:
            shutil.copyfileobj(src, out)
        return out.name, os.path.basename(pick.filename)


def html_tables(path: str, url: str = ""):
    """The biggest table on a web page, as a DataFrame."""
    import pandas as pd

    with open(path, "rb") as f:
        html = f.read().decode("utf-8", "ignore")
    try:
        tables = pd.read_html(io.StringIO(html))
    except (ValueError, ImportError):
        tables = []
    tables = [t for t in tables if len(t.columns) >= 2 and len(t) >= 1]
    if not tables and (drive := drive_name(url)) and re.search(r"<title>[^<]*(file deleted|not found)", html[:20000], re.I):
        raise FetchError(f"{drive} says this file was deleted or isn't there any more. Share a new link to it, "
                         "or download it and upload it here.", 400, "not_found")
    if not tables and (drive := drive_name(url)):
        raise FetchError(f"{drive} sent its web page instead of the file. Check the file is shared with "
                         "\"anyone with the link\", that it still exists, and that the link is to a file, not a folder. "
                         "Or download it and upload it here.", 400, "not_public")
    if not tables:
        raise FetchError("That address is a web page without a data table. Use the link to the file itself "
                         "(one that downloads a CSV, Excel, JSON or Parquet file).", 400, "web_page")
    best = max(tables, key=lambda t: len(t) * len(t.columns))
    if hasattr(best.columns, "levels"):
        best.columns = [" ".join(str(x) for x in c if not str(x).startswith("Unnamed")).strip() or f"column_{i + 1}"
                        for i, c in enumerate(best.columns)]
    return best


def resolve(path: str, declared: str, final_url: str, hint: str) -> tuple[str, str, list[str], str]:
    """(path, extension, files to delete, name of the file inside a zip). declared is the chosen format or 'auto'."""
    cleanup: list[str] = []
    inside = ""
    ctype, _, fname = hint.partition("|")
    url_name = os.path.basename(urllib.parse.urlsplit(final_url).path)
    for _ in range(3):
        if declared != "auto":
            return path, "." + declared, cleanup, inside
        ext = _ext_of(fname) or _ext_of(url_name) or _CTYPES.get(ctype, "")
        sniffed = _sniff(path)
        # Trust the bytes over a wrong label (a "file.csv" that is really an HTML error page, etc.)
        if sniffed in (".parquet", ".gz", ".zip", ".xlsx", ".xls", ".html") or not ext or ext == ".txt":
            ext = sniffed
        elif ext in (".json", ".jsonl") and sniffed not in (".json", ".jsonl"):
            ext = sniffed
        if ext in (".gz", ".zip"):
            new, inner = _unpack(path, ext)
            cleanup.append(new)
            inside = inner or inside
            path, fname, url_name, ctype = new, inner or url_name.removesuffix(".gz"), "", ""
            continue
        return path, ext, cleanup, inside
    raise FetchError("The file is packed too many times.", 400, "nested")


def nice_name(final_url: str, hint: str) -> str:
    fname = hint.partition("|")[2]
    base = fname or os.path.basename(urllib.parse.urlsplit(final_url).path) or urllib.parse.urlsplit(final_url).hostname or "download"
    for ext in (".gz",) + DATA_EXTS + (".zip", ".html", ".htm"):
        if base.lower().endswith(ext):
            base = base[: -len(ext)]
    return base or "download"
