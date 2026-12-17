"""connect.url takes any web address: share links, redirects, files without an extension, zip/gzip, web pages."""
import gzip
import io
import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd
import pytest
from conftest import run

from engine import urlfetch as uf

CSV = b"region,amount\nNorth,10\nSouth,20\nEast,30\n"


def _xlsx() -> bytes:
    buf = io.BytesIO()
    pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_excel(buf, index=False)
    return buf.getvalue()


def _zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("__MACOSX/._data.csv", b"junk")
        z.writestr("readme.txt", b"hello")
        z.writestr("folder/data.csv", CSV + b"West,40\n")
    return buf.getvalue()


ROUTES = {
    "/plain.csv": (200, "text/csv", CSV, {}),
    "/named.csv": (200, "text/csv", b"k,v\nx,9\n", {}),
    "/noext": (200, "application/octet-stream", CSV, {}),
    "/download?id=7": (200, "application/octet-stream", _xlsx(), {"Content-Disposition": 'attachment; filename="report.xlsx"'}),
    "/data.json": (200, "application/json", json.dumps({"data": [{"a": 1}, {"a": 2}]}).encode(), {}),
    "/rows": (200, "application/x-ndjson", b'{"a":1}\n{"a":2}\n{"a":3}\n', {}),
    "/tabs.txt": (200, "text/plain", b"a\tb\n1\t2\n3\t4\n", {}),
    "/pack.zip": (200, "application/zip", _zip(), {}),
    "/data.csv.gz": (200, "application/gzip", gzip.compress(CSV), {}),
    "/lying.csv": (200, "text/csv", _xlsx(), {}),
    "/page": (200, "text/html", b"<html><body><p>x</p><table><tr><th>k</th><th>v</th></tr><tr><td>a</td><td>1</td></tr>"
                               b"<tr><td>b</td><td>2</td></tr></table></body></html>", {}),
    "/blank-page": (200, "text/html", b"<html><body><p>Just words</p></body></html>", {}),
    "/r1": (302, "text/plain", b"", {"Location": "/r2"}),
    "/r2": (301, "text/plain", b"", {"Location": "/plain.csv"}),
    "/loop": (302, "text/plain", b"", {"Location": "/loop"}),
    "/private": (403, "text/plain", b"no", {}),
    "/empty.csv": (200, "text/csv", b"", {}),
}
HITS: dict[str, int] = {}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        HITS[self.path] = HITS.get(self.path, 0) + 1
        if self.path == "/busy" and HITS[self.path] == 1:
            self.send_response(429)
            self.send_header("Retry-After", "0")
            self.end_headers()
            return
        status, ctype, body, headers = ROUTES.get(self.path, (200, "text/csv", CSV, {}) if self.path == "/busy" else (404, "text/plain", b"", {}))
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in headers.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture
def local_ok(monkeypatch):
    monkeypatch.setenv("ENGINE_ALLOW_PRIVATE_NETWORK", "1")


def _import(client, url, **params):
    r = client.post("/v2/run/connect.url", json={"params": {"url": url, **params}, "mode": "sync", "use_cache": False})
    return r.status_code, r.json()


@pytest.mark.parametrize("path,rows,cols", [
    ("/plain.csv", 3, 2), ("/noext", 3, 2), ("/download?id=7", 2, 2), ("/data.json", 2, 1), ("/rows", 3, 1),
    ("/tabs.txt", 2, 2), ("/pack.zip", 4, 2), ("/data.csv.gz", 3, 2), ("/lying.csv", 2, 2), ("/page", 2, 2),
    ("/r1", 3, 2), ("/busy", 3, 2),
])
def test_any_address_imports(client, server, local_ok, path, rows, cols):
    status, body = _import(client, server + path)
    assert status == 200, body
    d = body["result"]["dataset"]
    assert d["rows"] == rows and len(d["columns"]) == cols


def test_names_come_from_the_file(client, server, local_ok):
    assert _import(client, server + "/download?id=7")[1]["result"]["dataset"]["name"] == "report"
    assert _import(client, server + "/pack.zip")[1]["result"]["dataset"]["name"] == "data"
    assert _import(client, server + "/named.csv", name="Mine")[1]["result"]["dataset"]["name"] == "Mine"


@pytest.mark.parametrize("path,code,words", [
    ("/private", "not_public", "isn't public"), ("/missing", "not_found", "404"), ("/loop", "redirects", "too many"),
    ("/blank-page", "web_page", "web page"), ("/empty.csv", "empty", "empty"),
])
def test_clear_errors(client, server, local_ok, path, code, words):
    status, body = _import(client, server + path)
    assert status == 400 and body["code"] == code and words in body["detail"]


def test_chosen_format_wins(client, server, local_ok):
    status, body = _import(client, server + "/tabs.txt", format="tsv")
    assert status == 200 and len(body["result"]["dataset"]["columns"]) == 2


def test_every_redirect_hop_is_checked(server):
    seen = []

    def check(host):
        seen.append(host)
        if len(seen) > 1:
            raise uf.FetchError("private", 400, "private_host")

    with pytest.raises(uf.FetchError):
        uf.download(server + "/r1", 10_000, check)
    assert len(seen) == 2


def test_private_addresses_refused(client, server):
    status, body = _import(client, server + "/plain.csv")
    assert status == 400 and "private" in body["detail"]


@pytest.mark.parametrize("given,expected", [
    ("https://github.com/o/r/blob/main/data/x.csv", "https://raw.githubusercontent.com/o/r/main/data/x.csv"),
    ("github.com/o/r/raw/main/x.csv", "https://raw.githubusercontent.com/o/r/main/x.csv"),
    ("https://gist.github.com/amy/0123abcd", "https://gist.githubusercontent.com/amy/0123abcd/raw"),
    ("https://gitlab.com/g/p/-/blob/main/x.csv", "https://gitlab.com/g/p/-/raw/main/x.csv"),
    ("https://bitbucket.org/o/r/src/main/x.csv", "https://bitbucket.org/o/r/raw/main/x.csv"),
    ("https://huggingface.co/datasets/a/b/blob/main/t.csv", "https://huggingface.co/datasets/a/b/resolve/main/t.csv"),
    ("https://docs.google.com/spreadsheets/d/ABC_12-x/edit#gid=345", "https://docs.google.com/spreadsheets/d/ABC_12-x/export?format=csv&gid=345"),
    ("https://docs.google.com/spreadsheets/d/ABC/edit?usp=sharing", "https://docs.google.com/spreadsheets/d/ABC/export?format=csv"),
    ("https://docs.google.com/spreadsheets/d/e/2PACX-1/pubhtml", "https://docs.google.com/spreadsheets/d/e/2PACX-1/pub?output=csv"),
    ("https://drive.google.com/file/d/FILE1/view?usp=sharing", "https://drive.usercontent.google.com/download?id=FILE1&export=download&confirm=t"),
    ("https://drive.google.com/open?id=FILE2", "https://drive.usercontent.google.com/download?id=FILE2&export=download&confirm=t"),
    ("https://www.dropbox.com/scl/fi/abc/x.csv?rlkey=k&dl=0", "https://www.dropbox.com/scl/fi/abc/x.csv?rlkey=k&dl=1"),
    ("https://co.sharepoint.com/:x:/g/abc", "https://co.sharepoint.com/:x:/g/abc?download=1"),
    ("https://1drv.ms/u/s!AbC?e=x", "https://1drv.ms/u/s!AbC?e=x"),
    ("https://onedrive.live.com/:u:/g/personal/A/s!B?resid=A!5&redeem=x", "https://onedrive.live.com/:u:/g/personal/A/s!B?resid=A!5&redeem=x&download=1"),
    ("https://onedrive.live.com/redir?resid=R1&authkey=K1", "https://onedrive.live.com/download?resid=R1&authkey=K1"),
    ("https://www.dropbox.com/s/abc/x.csv?dl=0", "https://www.dropbox.com/s/abc/x.csv?dl=1"),
    ("https://app.box.com/s/abc123", "https://app.box.com/s/abc123"),
    ("https://example.com/data.csv#top", "https://example.com/data.csv"),
])
def test_share_links_become_downloads(given, expected):
    assert uf.direct_link(given) == expected


def test_folder_links_get_a_clear_answer():
    with pytest.raises(uf.FetchError) as err:
        uf.download("https://github.com/a/b/tree/main/data", 1000, lambda h: None)
    assert err.value.code == "folder"


def test_csv_with_late_quoted_commas(client, server, local_ok):
    rows = "".join(f"{i},{i}\n" for i in range(30000)) + '"Korea, South",1\n'
    ROUTES["/late.csv"] = (200, "text/csv", ("place,n\n" + rows).encode(), {})
    status, body = _import(client, server + "/late.csv")
    assert status == 200, body
    assert body["result"]["dataset"]["rows"] == 30001



def test_drive_web_page_gets_a_drive_answer(tmp_path):
    page = tmp_path / "p.html"
    page.write_text("<!doctype html><html><head></head><body>Sign in</body></html>")
    with pytest.raises(uf.FetchError) as err:
        uf.html_tables(str(page), "https://www.dropbox.com/scl/fi/abc/x.csv?dl=1")
    assert err.value.code == "not_public" and "Dropbox" in str(err.value)
    with pytest.raises(uf.FetchError) as err:
        uf.html_tables(str(page), "https://example.com/page")
    assert err.value.code == "web_page"
    deleted = tmp_path / "d.html"
    deleted.write_text("<html><head><title>Dropbox - File Deleted - Simplify your life</title></head><body></body></html>")
    with pytest.raises(uf.FetchError) as err:
        uf.html_tables(str(deleted), "https://www.dropbox.com/scl/fi/abc/x.csv?dl=1")
    assert err.value.code == "not_found" and "deleted" in str(err.value)
    assert uf.drive_name("https://onedrive.live.com/x") == "OneDrive"
    assert uf.drive_name("https://www.google.com/x") == ""


class _Page:
    def __init__(self, text, status=200):
        self.text, self.status_code = text, status

    def close(self):
        pass


class _Box:
    def __init__(self, text):
        self.text = text

    def get(self, url, **kw):
        return _Page(self.text)


def test_box_links_use_the_download_route():
    page = '{"itemType":"file","typedID":"f_123","name":"sales.csv"}'
    got = uf._box_file(_Box(page), "https://app.box.com/s/abc123")
    assert got == "https://app.box.com/index.php?rm=box_download_shared_file&shared_name=abc123&file_id=f_123"
    assert uf._box_file(_Box("<html></html>"), "https://app.box.com/s/abc123") == "https://app.box.com/shared/static/abc123"
    with pytest.raises(uf.FetchError) as err:
        uf._box_file(_Box('{"itemType":"folder","typedID":"d_9"}'), "https://app.box.com/s/abc123")
    assert err.value.code == "folder"
    assert uf.box_share("https://app.box.com/s/abc123") == "abc123"
    assert uf.box_share("https://app.box.com/shared/static/abc123") == ""


@pytest.mark.parametrize("url", [
    "https://login.live.com/login.srf?wa=x",
    "https://onedrive.live.com/personal/x/_layouts/15/Authenticate.aspx?Source=y",
    "https://onedrive.live.com/_forms/default.aspx?ReturnUrl=z",
    "https://accounts.google.com/ServiceLogin?continue=x",
])
def test_sign_in_pages_are_spotted(url):
    assert uf.needs_sign_in(url)


class _Hop:
    status_code, is_redirect, headers = 302, True, {"location": "https://login.live.com/login.srf?wa=1"}

    def close(self):
        pass


def test_sign_in_redirect_gets_a_clear_answer():
    class Redirect:
        def get(self, url, **kw):
            return _Hop()
    with pytest.raises(uf.FetchError) as err:
        uf.download("https://onedrive.live.com/:u:/g/personal/A/s!B?resid=A!5", 1000, lambda h: None, session=Redirect())
    assert err.value.code == "not_public" and "OneDrive asks for a sign-in" in str(err.value)
