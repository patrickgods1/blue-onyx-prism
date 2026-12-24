"""End-to-end check of `import_footage.py fetch-url` with the real yt-dlp, against local servers only.

Each case runs the script's `fetch_url` in a process of its own, with a private home folder, the
fake programs of this test first on PATH and no internet: one local server stands for the public
site, a second one for a machine on the operator's network, which must never see a connection.
Both are on 127.0.0.1, an address the import refuses, so the "public" one is added to the
endpoints the script exempts (the place the operator's proxy has); the proxy case adds nothing.

Checked: downloads that must work (a file, HLS, DASH, through a proxy), connections that must be
refused (a redirect, a playlist or manifest segment, a key, a name whose DNS answer changed), no
plugin loaded and no program started (each with a control run in which it is), a format that needs
another program, or has no key, passed over for the next best, no secret of the URL in the output or
argv, and after each download, good or bad, no file left in the temp folder, the working folder or
beside the video.

Needs yt-dlp: the interpreter's own, or the folder BOP_TEST_SITE names (put first on `sys.path`).
Without it the test is skipped, or fails with BOP_REQUIRE_PYTHON=1 (CI). Run with `-I`.
Usage: python -I scripts/ci/test_import_fetch.py [case ...]   (BOP_IMPORT_SCRIPT: another copy of the script)
"""

from __future__ import annotations

import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(os.environ.get("BOP_IMPORT_SCRIPT") or ROOT / "scripts" / "import_footage.py")
SITE = os.environ.get("BOP_TEST_SITE", "")
SECRET = "s3cr3tSignature.AbC+dEf"
MEDIA = bytes(range(256)) * 64

# Loads the script and runs its `fetch_url`. argv: script, then the case as JSON.
CHILD = r"""
import argparse, importlib.util, json, os, socket, sys
from pathlib import Path
cfg = json.loads(sys.argv[2])
# Windows' rule on every system: a file that is still open cannot be removed.
real_remove = os.remove
def remove_closed(path, **k):
    for fd in range(3, 256):
        try:
            still_open = os.path.samestat(os.fstat(fd), os.stat(path))
        except OSError:
            continue
        if still_open:
            raise PermissionError(13, "still open", str(path))
    real_remove(path, **k)
if os.name != "nt":
    os.remove = os.unlink = remove_closed
if cfg["site"]:
    sys.path.insert(0, cfg["site"])
spec = importlib.util.spec_from_file_location("under_test", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
if cfg["exempt"] and hasattr(mod, "proxy_endpoints"):
    own = mod.proxy_endpoints
    mod.proxy_endpoints = lambda: own() + [tuple(e) for e in cfg["exempt"]]
if cfg["dns"]:
    real = socket.getaddrinfo
    socket.getaddrinfo = lambda host, *a, **k: real(cfg["dns"].get(host, host), *a, **k)
url = Path(cfg["url_file"])
a = argparse.Namespace(url_file=url, url=json.loads(url.read_text())["url"], out=Path(cfg["out"]),
                       max_bytes=50_000_000, max_height=1080)
sys.exit(mod.fetch_url(a))
"""

# yt-dlp as it behaves by default: loads plugins and looks for ffmpeg.
CONTROL = r"""
import sys
if sys.argv[1]:
    sys.path.insert(0, sys.argv[1])
import yt_dlp
from yt_dlp.postprocessor.ffmpeg import FFmpegPostProcessor
yt_dlp.YoutubeDL({"quiet": True})
print("ffmpeg", FFmpegPostProcessor().available)
"""


class Server:
    """A local HTTP server: `routes` maps a path to (status, headers, body); every connection is
    counted, so a refused one is known never to have been made."""

    def __init__(self, routes: dict):
        self.routes = routes
        self.connections = 0
        self.paths: list[str] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def setup(self):
                outer.connections += 1
                super().setup()

            def do_GET(self):
                outer.paths.append(self.path)
                path = self.path.split("://", 1)[-1]
                path = "/" + path.split("/", 1)[-1] if "://" in self.path else path
                status, headers, body = outer.routes.get(path.split("?")[0], (404, {}, b"no"))
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if self.command == "GET":
                    self.wfile.write(body)

            do_HEAD = do_GET

            def log_message(self, *_):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


MP4 = (200, {"Content-Type": "video/mp4"}, MEDIA)


def hls(*segments: str, key: str = "") -> tuple:
    text = "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:4\n" + key
    text += "".join(f"#EXTINF:4,\n{s}\n" for s in segments) + "#EXT-X-ENDLIST\n"
    return 200, {"Content-Type": "application/vnd.apple.mpegurl"}, text.encode()


def dash(base: str) -> tuple:
    text = f"""<?xml version="1.0"?>
<MPD xmlns="urn:mpeg:dash:schema:mpd:2011" type="static" mediaPresentationDuration="PT8S" minBufferTime="PT2S"
 profiles="urn:mpeg:dash:profile:isoff-main:2011"><Period><AdaptationSet mimeType="video/mp4">
<Representation id="v1" codecs="avc1.4d401f" width="640" height="360" bandwidth="100000"><BaseURL>{base}</BaseURL>
<SegmentList duration="4" timescale="1"><Initialization sourceURL="init.mp4"/><SegmentURL media="s1.mp4"/>
<SegmentURL media="s2.mp4"/></SegmentList></Representation></AdaptationSet></Period></MPD>"""
    return 200, {"Content-Type": "application/dash+xml"}, text.encode()


class Case:
    """Two servers, a private home with a planted plugin, fake programs on PATH."""

    def __init__(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="bop-import-fetch-"))
        self.private = Server({"/v.mp4": MP4, "/s1.ts": MP4, "/s1.mp4": MP4, "/init.mp4": MP4, "/key": (200, {}, b"k" * 16)})
        self.public = Server({"/v.mp4": MP4, "/s1.ts": MP4, "/s2.ts": MP4, "/init.mp4": MP4, "/s1.mp4": MP4, "/s2.mp4": MP4})
        self.marker = self.tmp / "started.txt"
        home = self.tmp / "home"
        plugin = home / ".yt-dlp" / "plugins" / "planted" / "yt_dlp_plugins" / "extractor"
        plugin.mkdir(parents=True)
        (plugin / "planted.py").write_text(f"open({str(self.marker)!r}, 'a').write('plugin\\n')\n")
        programs = self.tmp / "bin"
        programs.mkdir()
        for name in ("ffmpeg", "ffprobe", "rtmpdump", "deno", "phantomjs"):
            p = programs / name
            p.write_text(f"#!/bin/sh\necho {name} >> '{self.marker}'\necho '{name} version 7.0'\n")
            p.chmod(0o755)
        self.env = {k: v for k, v in os.environ.items()
                    if k.upper() in ("SYSTEMROOT", "SYSTEMDRIVE", "PATHEXT", "COMSPEC")}
        # yt-dlp puts its test files into the temp folder, on Windows into the working folder.
        self.temp, self.cwd = self.tmp / "temp", self.tmp / "cwd"
        self.temp.mkdir()
        self.cwd.mkdir()
        self.env.update(HOME=str(home), USERPROFILE=str(home), NO_PROXY="",
                        TEMP=str(self.temp), TMP=str(self.temp), TMPDIR=str(self.temp),
                        PATH=str(programs) + os.pathsep + os.environ.get("PATH", ""))

    def close(self) -> None:
        self.private.close()
        self.public.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def started(self) -> str:
        """What the planted plugin and the fake programs wrote, then forgotten."""
        text = self.marker.read_text() if self.marker.exists() else ""
        self.marker.unlink(missing_ok=True)
        return text

    def control(self) -> str:
        r = subprocess.run([sys.executable, "-I", "-B", "-c", CONTROL, SITE], env=self.env, capture_output=True,
                           text=True, timeout=120, stdin=subprocess.DEVNULL)
        assert r.returncode == 0, r.stderr
        return self.started()

    def fetch(self, url: str, exempt: bool = True, env: dict | None = None, dns: dict | None = None):
        """(exit code, all output, the `fetched` event or None, the file's bytes or None)."""
        out = Path(tempfile.mkdtemp(dir=self.tmp)) / "dl"
        url_file = self.tmp / "url.json"
        url_file.write_text(json.dumps({"url": url, "shown": "SHOWN"}))
        cfg = {"site": SITE, "url_file": str(url_file), "out": str(out), "dns": dns or {},
               "exempt": [["127.0.0.1", self.public.port]] if exempt else []}
        r = subprocess.run([sys.executable, "-I", "-B", "-c", CHILD, str(SCRIPT), json.dumps(cfg)],
                           env={**self.env, **(env or {})}, capture_output=True, text=True, timeout=180,
                           stdin=subprocess.DEVNULL, cwd=self.cwd)
        text = r.stdout + r.stderr
        events = [json.loads(l[8:]) for l in r.stdout.splitlines() if l.startswith("@import ")]
        got = next((e for e in events if e["event"] == "fetched"), None)
        data = Path(got["file"]).read_bytes() if got else None
        left = [p for d in (self.temp, self.cwd, out) if d.exists() for p in d.iterdir()]
        # A failed download keeps the part it has, beside its state: a second run goes on from there.
        kept = (Path(got["file"]).name,) if got else ("video.mp4.part", "video.mp4.ytdl")
        left = [str(p.relative_to(self.tmp)) for p in left if p.parent != out or p.name not in kept]
        assert not left, f"files left behind: {left}"
        return r.returncode, text, got, data

    def accepted(self, url: str, want: bytes, **kw) -> dict:
        code, text, got, data = self.fetch(url, **kw)
        assert code == 0 and got, f"not downloaded ({code}): {text}"
        assert data == want, f"{len(data)} bytes, expected {len(want)}"
        return got

    def refused(self, url: str, **kw) -> str:
        code, text, got, _ = self.fetch(url, **kw)
        assert self.private.connections == 0, f"the private server was reached: {self.private.paths}"
        assert code != 0 and got is None, f"not refused ({code}): {text}"
        assert "private or local address" in text, f"the refusal does not say why: {text}"
        return text


def a_file_is_downloaded_also_after_a_redirect(c: Case) -> None:
    c.public.routes["/go"] = (302, {"Location": "/v.mp4"}, b"")
    c.accepted(c.public.url + "/v.mp4", MEDIA)
    c.accepted(c.public.url + "/go", MEDIA)


def hls_and_dash_are_downloaded_without_ffmpeg(c: Case) -> None:
    c.public.routes["/a.m3u8"] = hls("s1.ts", "s2.ts")
    c.public.routes["/a.mpd"] = dash(c.public.url + "/")
    c.accepted(c.public.url + "/a.m3u8", MEDIA * 2)
    c.accepted(c.public.url + "/a.mpd", MEDIA * 3)
    assert c.started() == "", "a program was started"


def a_redirect_to_a_private_address_is_refused(c: Case) -> None:
    for host in ("127.0.0.1", "localhost"):
        c.public.routes["/go"] = (302, {"Location": f"http://{host}:{c.private.port}/v.mp4"}, b"")
        c.refused(c.public.url + "/go")


def a_name_whose_dns_answer_changed_is_refused(c: Case) -> None:
    c.refused(f"http://changed.example:{c.private.port}/v.mp4", dns={"changed.example": "127.0.0.1"})


def segments_and_keys_on_a_private_address_are_refused(c: Case) -> None:
    c.public.routes["/a.m3u8"] = hls(c.private.url + "/s1.ts", "s2.ts")
    c.refused(c.public.url + "/a.m3u8")
    c.public.routes["/k.m3u8"] = hls("s1.ts", key=f'#EXT-X-KEY:METHOD=AES-128,URI="{c.private.url}/key"\n')
    c.refused(c.public.url + "/k.m3u8")
    c.public.routes["/a.mpd"] = dash(c.private.url + "/")
    c.refused(c.public.url + "/a.mpd")


def the_operators_proxy_is_used_wherever_it_is(c: Case) -> None:
    env = {"HTTP_PROXY": c.public.url.replace("127.0.0.1", "localhost")}
    if os.name != "nt":
        env["http_proxy"] = env["HTTP_PROXY"]
    c.accepted("http://video.invalid/v.mp4", MEDIA, exempt=False, env=env)
    assert all(p.startswith("http://video.invalid/") for p in c.public.paths), c.public.paths


def a_planted_plugin_is_not_loaded(c: Case) -> None:
    assert "plugin" in c.control(), "the control run did not load the planted plugin: this test shows nothing"
    c.accepted(c.public.url + "/v.mp4", MEDIA)
    assert "plugin" not in c.started(), "the planted plugin ran"


def no_program_is_started(c: Case) -> None:
    if os.name == "nt":
        print("  (the fake programs are shell scripts: skipped on Windows)")
        return
    assert "ffmpeg" in c.control(), "the control run did not start the fake ffmpeg: this test shows nothing"
    # An encryption the native HLS downloader hands to ffmpeg.
    c.public.routes["/enc.m3u8"] = hls("s1.ts", key='#EXT-X-KEY:METHOD=SAMPLE-AES,URI="key"\n')
    code, text, _, _ = c.fetch(c.public.url + "/enc.m3u8")
    assert code != 0, text
    started = c.started()
    assert "ffmpeg" not in started and "ffprobe" not in started, f"started: {started}"


def a_format_that_cannot_be_had_is_passed_over(c: Case) -> None:
    key = '#EXT-X-KEY:METHOD=SAMPLE-AES,URI="key"\n'
    c.public.routes["/high.m3u8"] = hls("s1.ts", key=key)
    c.public.routes["/low.m3u8"] = hls("s1.ts", "s2.ts")
    master = ("#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=900000,RESOLUTION=1280x720,CODECS=\"avc1.4d401f\"\nhigh.m3u8\n"
              "#EXT-X-STREAM-INF:BANDWIDTH=100000,RESOLUTION=640x360,CODECS=\"avc1.4d401f\"\nlow.m3u8\n")
    c.public.routes["/master.m3u8"] = (200, {"Content-Type": "application/vnd.apple.mpegurl"}, master.encode())
    c.accepted(c.public.url + "/master.m3u8", MEDIA * 2)
    # One whose key is gone: yt-dlp has its first segment by then.
    c.public.routes["/high.m3u8"] = hls("s1.ts", key='#EXT-X-KEY:METHOD=AES-128,URI="gone.key"\n')
    c.accepted(c.public.url + "/master.m3u8", MEDIA * 2)
    assert "/gone.key" in c.public.paths, "the variant without its key was not tried: this test shows nothing"
    smil = (f'<smil><head/><body><switch><video src="mp4:x.mp4" streamer="rtmp://127.0.0.1:{c.private.port}/app" height="1080" '
            f'system-bitrate="9000000"/><video src="{c.public.url}/v.webm" height="360" system-bitrate="100000"/>'
            "</switch></body></smil>")
    c.public.routes["/v.webm"] = (200, {"Content-Type": "video/webm"}, MEDIA)
    c.public.routes["/a.smil"] = (200, {"Content-Type": "application/smil+xml"}, smil.encode())
    c.accepted(c.public.url + "/a.smil", MEDIA)
    assert c.private.connections == 0
    assert c.started() == "", "a program was started"


def the_urls_secrets_stay_out_of_the_output(c: Case) -> None:
    query = f"?sig={SECRET}&k=1.2#frag-{SECRET}"
    got = c.accepted(c.public.url + "/v.mp4" + query, MEDIA)
    assert any(SECRET in p for p in c.public.paths), "the site must still get the whole URL"
    assert "s3cr3t" not in json.dumps(got), got
    assert got["webpage_url"] == c.public.url + "/v.mp4", got
    c.public.routes["/go"] = (302, {"Location": f"{c.private.url}/v.mp4{query}"}, b"")
    for url in (c.public.url + "/gone.mp4" + query, c.public.url + "/go" + query):
        code, text, _, _ = c.fetch(url)
        assert code != 0, text
        assert "s3cr3t" not in text, f"the output names the secret: {text}"
        assert "SHOWN" in text, f"the error does not name the video: {text}"


CASES = [
    a_file_is_downloaded_also_after_a_redirect,
    hls_and_dash_are_downloaded_without_ffmpeg,
    a_redirect_to_a_private_address_is_refused,
    a_name_whose_dns_answer_changed_is_refused,
    segments_and_keys_on_a_private_address_are_refused,
    the_operators_proxy_is_used_wherever_it_is,
    a_planted_plugin_is_not_loaded,
    no_program_is_started,
    a_format_that_cannot_be_had_is_passed_over,
    the_urls_secrets_stay_out_of_the_output,
]


def main() -> int:
    probe = ("import sys\nif sys.argv[1]: sys.path.insert(0, sys.argv[1])\n"
             "import yt_dlp.version as v; print(v.__version__)")
    r = subprocess.run([sys.executable, "-I", "-B", "-c", probe, SITE], capture_output=True, text=True)
    if r.returncode != 0:
        if os.environ.get("BOP_REQUIRE_PYTHON", "0") not in ("", "0"):
            print("import fetch: yt-dlp is not installed, and BOP_REQUIRE_PYTHON forbids skipping")
            return 1
        print("import fetch: skipped, no yt-dlp in this Python (BOP_TEST_SITE names a folder that has it)")
        return 0
    print(f"import fetch: yt-dlp {r.stdout.strip()}")
    failed = []
    for case in CASES:
        if sys.argv[1:] and case.__name__ not in sys.argv[1:]:
            continue
        c = Case()
        try:
            case(c)
            print(f"{case.__name__}: ok")
        except AssertionError as e:
            failed.append(case.__name__)
            print(f"{case.__name__}: FAILED: {str(e)[-1500:]}")
        finally:
            c.close()
    if failed:
        print(f"import fetch: {len(failed)} case(s) failed: {', '.join(failed)}")
        return 1
    print("import fetch ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
