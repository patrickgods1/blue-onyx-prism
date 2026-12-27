#!/usr/bin/env python
"""Footage import helpers of Blue Onyx Prism (`blue-onyx-prism train import`).

The service plans an import and writes the frames into the dataset folder itself; this script only
does what needs the training environment's libraries:

  extract    Decode a video with PyAV (its bundled FFmpeg, LGPL) and keep the frames FFmpeg's
             `select` filter passes (--select: the expression the service built from the scene-change
             threshold, the maximum frame rate and the keep-one-every interval), at most
             --max-frames. Writes f_<n>.jpg (quality 92) into --out and one `frame` event per frame
             (file, time in seconds from the first frame, stored size w/h, source size sw/sh, the
             frame's own time `pts` in seconds and its decode index `n`, and `full` when the file
             is the full-resolution frame). --max-side N stores the frames at most N px on the long
             side (the candidate pass: the analysis needs no more; the frames kept are extracted
             again at full resolution by `frames`); 0 keeps the full resolution. --hwaccel auto decodes on the platform's hardware
             decoder when this FFmpeg has one (d3d11va on Windows, cuda then vaapi on Linux; software
             on macOS, where VideoToolbox measured slower), with PyAV's software fallback for
             streams it cannot take. A decoder that cannot open the video makes it try the next
             one in that order, then software; a hardware decode error decodes the video again in
             software from the start (no seek; the frames already passed are skipped by time, or
             by count when frames carry no time). The `start` event names the decoder
             (`hw:<type>` or `sw`), a fallback sends a `decoder` event. `done` reports `capped`
             when the video had more than --max-frames to give (a further frame passed the
             filter within LOOKAHEAD_S after the quota, or decoding stopped there with frames
             left).
  frames     Extract the frames listed in --list (JSON: [{"name", "pts", "n"}], from extract's
             `frame` events) again at full resolution (quality 92, like extract without
             --max-side) into --out: a seek per frame (decoding on when the next one is close),
             matched by `pts`, else by the decode index `n` (one pass from the start). One `frame`
             event per written file (name, pts, n, w, h), a `missing` event for each frame not
             found (the file is not written), then `done`. --hwaccel as for extract.
  fetch-url  Download one video with yt-dlp (no playlists, no live streams, video-only formats up to
             --max-height so no ffmpeg binary is needed to merge streams, at most --max-bytes).
             --url-file is JSON: `url`, and `shown`, the text that stands for it in messages. A URL can
             hold a password or a signature, so it is never an argument, and `Redactor` keeps its
             query out of everything printed.
             Prints a `fetched` event with the file and what the site reports (title, uploader,
             licence, page URL) for the provenance record. The service checked the URL against its
             denylist and the user confirmed the licence before this runs.
             The service's rules for addresses hold for every connection too (`ConnectGuard`):
             redirects, playlist segments and a DNS answer that changed never reach an internal
             address. Only the operator's proxy is exempt; what is behind it is not checked.
             yt-dlp runs without plugins and starts no other program, ffmpeg included: only its own
             http(s), HLS and DASH downloaders are used, since another program's connections could
             not be checked.
  embed      SigLIP 2 image embeddings (L2-normalized float32, row-major) of the images listed in
             --list, written to --out; the service picks the frames (k-center greedy) from them.

Progress: one stdout line `@import {json}` per event; everything else is log output. Files are
written atomically (a temporary name, then renamed). A full disk ends the run with
"error: no space left on device ..." (the service turns it into its own message).

    python scripts/import_footage.py --self-check
    python scripts/import_footage.py --self-test     # the pure helpers, no PyAV needed
    python scripts/import_footage.py extract --video clip.mp4 --out frames/ --hwaccel auto \\
        --select "if(isnan(prev_selected_t),1,gt(scene,0.3)*gte(t-prev_selected_t,0.5)+gte(t-prev_selected_t,10))"
    python scripts/import_footage.py frames --video clip.mp4 --out full/ --list keep.json
    python scripts/import_footage.py fetch-url --url-file url.json --out dl/
    python scripts/import_footage.py embed --list frames.txt --model <siglip2 dir> --out emb.f32
"""

from __future__ import annotations

import argparse
import errno
import gc
import ipaddress
import json
import math
import os
import re
import socket
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path


def log(msg: str) -> None:
    # `jsonable`: a site's text in it may hold half of a surrogate pair, which print refuses.
    print(jsonable(f"[import_footage] {msg}"), flush=True)


def jsonable(v):
    """`v` as plain JSON for a line the service reads: a NaN or an infinity as None, half of a
    surrogate pair in a text (a title cut inside an emoji, a file name that is not UTF-8) as
    U+FFFD (the service drops a whole line holding one of them), a numpy / torch scalar or array
    as its Python value (`tolist`), dicts, lists and tuples item by item, anything else as its
    text (a Path). Three scripts hold a copy (scripts/ci/test_parent_watch.py compares them)."""
    if v is None or isinstance(v, (bool, int)):
        return v
    if isinstance(v, str):
        return v.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {jsonable(str(k)): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    tolist = getattr(v, "tolist", None)
    if callable(tolist):
        try:
            return jsonable(tolist())
        except Exception:
            pass
    return jsonable(str(v))


def event(kind: str, **fields) -> None:
    """One `@import {json}` event: fields through `jsonable` (what a site reports can be anything),
    `allow_nan=False` so a NaN that slips past it fails here, not as a line the service drops."""
    fields["event"] = kind
    print("\n@import " + json.dumps(jsonable(fields), separators=(",", ":"), allow_nan=False), flush=True)


def fail(msg: str) -> None:
    raise SystemExit(f"[import_footage] error: {msg}")


# Errors of a full disk: ENOSPC / EDQUOT, and Windows' ERROR_DISK_FULL / ERROR_HANDLE_DISK_FULL.
DISK_FULL_ERRNOS = {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)}
DISK_FULL_WINERRORS = {112, 39}


def is_disk_full(e: BaseException) -> bool:
    """Whether `e` (or what caused it) says the disk is full."""
    seen = 0
    while e is not None and seen < 8:
        if isinstance(e, OSError) and (e.errno in DISK_FULL_ERRNOS
                                       or getattr(e, "winerror", None) in DISK_FULL_WINERRORS):
            return True
        e = e.__cause__ or e.__context__
        seen += 1
    return False


def save_jpeg(img, path: Path) -> None:
    """Write `img` (PIL) as a quality-92 JPEG at `path` atomically (temporary name, rename): a
    file in --out is always complete. A full disk ends the run with a message the service
    recognizes."""
    tmp = path.with_name(f".{path.name}.part")
    try:
        img.save(tmp, format="JPEG", quality=92)
        os.replace(tmp, path)
    except OSError as e:
        try:
            tmp.unlink()
        except OSError:
            pass
        if is_disk_full(e):
            fail(f"no space left on device writing {path} ({e})")
        raise


def scaled_size(w: int, h: int, max_side: int) -> tuple[int, int]:
    """(w, h) scaled to at most `max_side` on the long side (aspect kept, at least 1 px);
    unchanged when it already fits or `max_side` is 0."""
    if max_side <= 0 or max(w, h) <= max_side:
        return w, h
    if w >= h:
        return max_side, max(1, round(h * max_side / w))
    return max(1, round(w * max_side / h)), max_side


def watch_parent() -> None:
    """Exit when the process that started this one goes away (the service stopped, crashed or
    was killed). The service runs this script with a pipe as stdin that it never writes to and
    sets BOP_PARENT_PIPE=1: end of file on that pipe means the service is gone, at once. A check
    of the parent process id every 2 s stays as the fallback. On the way out the whole process
    group is killed when this process leads it (the service starts it as a group leader), so the
    helpers it started (data loader workers) end too. Run by hand (no BOP_PARENT_PIPE) stdin is
    never read. Windows: the service's job object ends the tree, and nothing reads stdin there
    (a thread blocked on a pipe stdin can stall other calls on that handle)."""
    if os.name == "nt":
        return
    import signal
    import threading
    import time as _time

    def gone(why: str) -> None:
        try:
            log(f"the parent process is gone ({why}); stopping")
        except Exception:  # noqa: BLE001 - the output pipe may be gone with the parent
            pass
        try:
            if os.getpgrp() == os.getpid():
                os.killpg(os.getpid(), signal.SIGKILL)
        finally:
            os._exit(3)

    if os.environ.get("BOP_PARENT_PIPE") == "1":
        def pipe() -> None:
            # os.read on the descriptor, not sys.stdin: a daemon thread blocked inside the
            # buffered reader would hold its lock at interpreter shutdown.
            try:
                while os.read(0, 4096):
                    pass
            except OSError:
                pass
            gone("its pipe closed")

        threading.Thread(target=pipe, name="parent-pipe", daemon=True).start()

    ppid = os.getppid()
    if ppid <= 1:
        return

    def loop() -> None:
        while True:
            _time.sleep(2)
            if os.getppid() != ppid:
                gone("this process was reparented")

    threading.Thread(target=loop, name="parent-watch", daemon=True).start()


def self_check() -> int:
    import importlib

    no_plugins()
    info = {}
    for mod in ("numpy", "PIL", "av", "yt_dlp"):
        m = importlib.import_module(mod)
        v = getattr(m, "__version__", None) or getattr(getattr(m, "version", None), "__version__", "?")
        info[mod] = str(v)
        log(f"self-check: {mod} {v}")
    import av

    lic = {}
    meta = getattr(getattr(av, "_core", None), "library_meta", None) or {}
    for k, v in meta.items():
        lic[k] = v.get("license")
    hw = hw_devices()
    order = hw_candidates("auto")
    log(f"self-check: hardware decoders {', '.join(hw) or 'none'}; auto tries "
        f"{', '.join(order + ['software']) if order else 'software only'}")
    event("self_check", ffmpeg_license=lic.get("libavcodec"), hwdevices=hw, **info)
    return 0


# Hardware decoders tried by --hwaccel auto, in order, per platform.
# macOS is left out: through PyAV, VideoToolbox decoded 1080p clips 2-4x slower (wall) than software
# on an M1 (docs/research/footage-import-2026-10.md), so `auto` decodes in software there.
HW_ORDER = {"win32": ["d3d11va"], "linux": ["cuda", "vaapi"]}


def hw_devices() -> list[str]:
    """The hardware device types this PyAV's FFmpeg was built with."""
    try:
        from av.codec.hwaccel import hwdevices_available
    except ImportError:
        return []
    try:
        return list(hwdevices_available())
    except Exception:  # noqa: BLE001
        return []


def hw_candidates(choice: str) -> list[str]:
    """The hardware device types to try in order (software after them): none for `off`, the
    named one when this FFmpeg has it, or the platform's HW_ORDER entries it has for `auto`."""
    if choice == "off":
        return []
    have = hw_devices()
    if choice != "auto":
        return [choice] if choice in have else []
    plat = "linux" if sys.platform.startswith("linux") else sys.platform
    return [t for t in HW_ORDER.get(plat, []) if t in have]


def open_video(path: Path, hw: str | None):
    """(container, stream, decoder label) of `path`, on the hardware decoder `hw` when given."""
    import av

    kw = {}
    if hw:
        from av.codec.hwaccel import HWAccel

        kw["hwaccel"] = HWAccel(device_type=hw, allow_software_fallback=True)
    container = av.open(str(path), **kw)
    if not container.streams.video:
        container.close()
        fail(f"{path} has no video stream")
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    decoder = f"hw:{hw}" if hw and stream.codec_context.is_hwaccel else "sw"
    return container, stream, decoder


# After --max-frames, decoding goes on this long (seconds of video, else frames) to see whether
# the filter passes one more frame (capped) or the video ends (not capped).
LOOKAHEAD_S = 12.0
LOOKAHEAD_FRAMES = 360


def open_first(video: Path, candidates: list[str]):
    """Open `video` on the first hardware decoder of `candidates` that opens it, else in software."""
    for hw in candidates:
        try:
            return open_video(video, hw)
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001
            log(f"hardware decoder {hw} could not open {video.name} ({e}); trying the next")
    try:
        return open_video(video, None)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        fail(f"cannot open {video}: {e} (is it a video file? Blue Iris .bvr clips must be exported to MP4 first)")


def extract(a) -> int:
    import av
    from PIL import Image  # noqa: F401  (frame.to_image needs Pillow)

    a.out.mkdir(parents=True, exist_ok=True)
    container, stream, decoder = open_first(a.video, hw_candidates(a.hwaccel))
    duration = None
    # An unset time base is a false AVRational(0, 1), not None (PyAV 19).
    if stream.duration is not None and stream.time_base:
        duration = float(stream.duration * stream.time_base)
    elif container.duration:
        duration = container.duration / 1_000_000
    event("start", video=str(a.video), width=stream.codec_context.width, height=stream.codec_context.height,
          duration=duration, fps=float(stream.average_rate) if stream.average_rate else None,
          codec=stream.codec_context.name, decoder=decoder)
    # The filter graph is built on the first decoded frame: a hardware decoder's codec context
    # reports the device's pixel format, while the frames arrive downloaded (e.g. nv12), so the
    # buffer takes the frame's own size and format; a frame that differs (a software fallback,
    # a size change) is converted to it.
    graph = None
    gfmt = None
    kept = decoded = 0
    last_report = time.time()
    t0 = None
    last_t = None
    # The graph passed a frame beyond --max-frames (it is not written).
    over = False

    def build(frame):
        nonlocal graph, gfmt
        graph = av.filter.Graph()
        gfmt = (frame.width, frame.height, frame.format.name)
        src = graph.add_buffer(width=frame.width, height=frame.height, format=frame.format.name,
                               time_base=stream.time_base)
        sel = graph.add("select", a.select)
        sink = graph.add("buffersink")
        src.link_to(sel)
        sel.link_to(sink)
        graph.configure()

    def drain() -> None:
        """Write the frames the graph has, up to --max-frames; a frame beyond it sets `over`."""
        nonlocal kept, over
        while not over:
            try:
                f = graph.pull()
            except (av.error.BlockingIOError, av.error.EOFError, BlockingIOError, EOFError):
                return
            if kept >= a.max_frames:
                over = True
                return
            t = float(f.time) if f.time is not None else 0.0
            name = f"f_{kept:06d}.jpg"
            w, h = scaled_size(f.width, f.height, a.max_side)
            full = (w, h) == (f.width, f.height)
            img = f.to_image() if full else f.to_image(width=w, height=h, interpolation="AREA")
            save_jpeg(img, a.out / name)
            kept += 1
            # The select filter passes the frame just pushed: its decode index is decoded - 1.
            event("frame", file=name, t=round(t - (t0 or 0.0), 3), w=w, h=h, sw=f.width, sh=f.height,
                  pts=float(f.time) if f.time is not None else None, n=decoded - 1, full=full)

    # capped: the video had more to give than --max-frames: the graph passed a further frame, or
    # decoding stopped LOOKAHEAD_S (else LOOKAHEAD_FRAMES frames) after the quota was reached
    # with frames left in the stream (not examined).
    capped = False
    look_t = None
    look_n = 0
    # After a hardware failure the video is decoded again in software from the start: the frames
    # already pushed are skipped by time (`last_t`) when the frames carry one, else by count.
    skip_t = None
    skip_n = 0
    redecoded = 0
    frames = container.decode(stream)
    while True:
        try:
            frame = next(frames)
        except StopIteration:
            break
        except av.error.FFmpegError as e:
            if decoder == "sw":
                raise
            log(f"hardware decoding of {a.video.name} failed ({e}); decoding again in software")
            container.close()
            container, stream, decoder = open_video(a.video, None)
            event("decoder", decoder=decoder, reason=str(e)[:200])
            skip_t, skip_n, redecoded = last_t, decoded, 0
            frames = container.decode(stream)
            continue
        if skip_n:
            redecoded += 1
            if frame.time is not None and skip_t is not None:
                if float(frame.time) <= skip_t:
                    continue
            elif redecoded <= skip_n:
                continue
        if kept >= a.max_frames:
            # Look a little further to tell "full" from "exactly enough": a frame the graph
            # passes now is one too many; past the look-ahead the rest is left unread.
            if look_n == 0:
                look_t = None if frame.time is None else float(frame.time) + LOOKAHEAD_S
            look_n += 1
            if look_n > LOOKAHEAD_FRAMES or (look_t is not None and frame.time is not None
                                              and float(frame.time) > look_t):
                capped = True
                break
        decoded += 1
        if frame.time is not None:
            last_t = float(frame.time)
            if t0 is None:
                t0 = last_t
        if graph is None:
            build(frame)
        elif (frame.width, frame.height, frame.format.name) != gfmt:
            frame = frame.reformat(width=gfmt[0], height=gfmt[1], format=gfmt[2])
        graph.push(frame)
        drain()
        if over:
            capped = True
            break
        if time.time() - last_report > 2 and frame.time is not None:
            event("progress", t=round(float(frame.time) - (t0 or 0.0), 1), duration=duration, frames=kept)
            last_report = time.time()
    if not capped and graph is not None:
        try:
            graph.push(None)
        except Exception:  # noqa: BLE001 - flushing an empty graph
            pass
        drain()
        capped = over
    container.close()
    event("done", frames=kept, decoded=decoded, duration=duration, capped=capped, decoder=decoder)
    return 0


# `frames`: decode on (instead of seeking) when the next frame is at most this far ahead.
SEEK_GAP_S = 3.0
# Seek this much earlier again when a seek landed after the frame (an imprecise index).
SEEK_BACK_S = (0.0, 10.0, 60.0)


def plan_targets(items: list[dict]) -> tuple[list[dict], list[dict]]:
    """The frames to extract again: (by time, sorted by pts; by decode index, sorted by n, for
    frames without a time). Entries without either are dropped (reported missing by the caller)."""
    by_pts = sorted((i for i in items if i.get("pts") is not None), key=lambda i: float(i["pts"]))
    by_n = sorted((i for i in items if i.get("pts") is None and i.get("n") is not None),
                  key=lambda i: int(i["n"]))
    return by_pts, by_n


def tolerance(fps) -> float:
    """How far a decoded frame's time may be from the recorded one and still be that frame: the
    same file decodes to the same timestamps, so a quarter frame, at most 10 ms."""
    if fps:
        return min(0.25 / float(fps), 0.01)
    return 0.01


def refetch(a) -> int:
    import av
    from PIL import Image  # noqa: F401  (frame.to_image needs Pillow)

    items = json.loads(a.list.read_text(encoding="utf-8"))
    a.out.mkdir(parents=True, exist_ok=True)
    by_pts, by_n = plan_targets(items)
    planned = {id(i) for i in by_pts} | {id(i) for i in by_n}
    written = missing = 0

    def miss(item, reason: str) -> None:
        nonlocal missing
        missing += 1
        event("missing", name=item.get("name"), pts=item.get("pts"), n=item.get("n"), reason=reason)

    for item in items:
        if id(item) not in planned:
            miss(item, "no time and no frame index recorded")
    if not by_pts and not by_n:
        event("done", written=0, missing=missing)
        return 0
    hw = hw_candidates(a.hwaccel)
    container, stream, decoder = open_first(a.video, hw)
    tol = tolerance(stream.average_rate)
    event("start", video=str(a.video), frames=len(by_pts) + len(by_n), decoder=decoder)

    def save(item, frame) -> None:
        nonlocal written
        name = str(item["name"])
        if "/" in name or "\\" in name or ".." in name:
            miss(item, "bad file name")
            return
        save_jpeg(frame.to_image(), a.out / name)
        written += 1
        event("frame", name=name, pts=item.get("pts"), n=item.get("n"), w=frame.width, h=frame.height)

    def reopen_sw(e) -> None:
        nonlocal container, stream, decoder
        log(f"hardware decoding of {a.video.name} failed ({e}); decoding again in software")
        container.close()
        container, stream, decoder = open_video(a.video, None)
        event("decoder", decoder=decoder, reason=str(e)[:200])

    # By time: seek to the keyframe before each frame, or decode on to it when it is close.
    frames = None
    pending = None  # a decoded frame not yet matched (it may be the next target)
    pos = None  # time of the last decoded frame
    for item in by_pts:
        target = float(item["pts"])
        found = None
        attempts = list(SEEK_BACK_S)
        must_seek = frames is None or pos is None or target < pos - tol or target - pos > SEEK_GAP_S
        while found is None:
            if must_seek:
                if not attempts:
                    break
                back = attempts.pop(0)
                offset = max(0.0, target - back)
                try:
                    container.seek(int(offset / stream.time_base), backward=True, any_frame=False,
                                   stream=stream)
                except av.error.FFmpegError as e:
                    log(f"seek to {offset:.3f} s failed ({e}); decoding from the start")
                    container.seek(0, stream=stream)
                    attempts = []
                frames = container.decode(stream)
                pending = None
                first = True
            else:
                first = False
            try:
                while True:
                    frame = pending if pending is not None else next(frames)
                    pending = None
                    if frame.time is None:
                        continue
                    t = float(frame.time)
                    pos = t
                    if t < target - tol:
                        first = False
                        continue
                    if abs(t - target) <= tol:
                        found = frame
                    else:
                        # Past the frame: keep it for the next target.
                        pending = frame
                    break
            except StopIteration:
                frames = None
                pos = None
            except av.error.FFmpegError as e:
                if decoder == "sw":
                    raise
                reopen_sw(e)
                frames, pending, pos, must_seek = None, None, None, True
                attempts = list(SEEK_BACK_S)
                continue
            if found is not None:
                break
            if must_seek and first and attempts:
                # The seek landed after the frame: try again from further back.
                continue
            break
        if found is None:
            miss(item, f"no frame at {target:.3f} s")
        else:
            save(item, found)

    # By index: one pass from the start, counting decoded frames.
    if by_n:
        container.close()
        container, stream, decoder = open_first(a.video, hw)
        frames = container.decode(stream)
        idx = -1
        k = 0
        try:
            for frame in frames:
                idx += 1
                while k < len(by_n) and int(by_n[k]["n"]) < idx:
                    miss(by_n[k], "frame index not reached")
                    k += 1
                if k >= len(by_n):
                    break
                if int(by_n[k]["n"]) == idx:
                    save(by_n[k], frame)
                    k += 1
        except av.error.FFmpegError as e:
            log(f"decoding {a.video.name} by frame index failed ({e})")
        for item in by_n[k:]:
            miss(item, "the video ended before this frame")
    container.close()
    event("done", written=written, missing=missing, decoder=decoder)
    return 0


def self_test_addresses() -> None:
    """The address rules and the guard on real sockets of this machine (no yt-dlp)."""
    import http.server
    import subprocess
    import threading

    for ip in ("127.0.0.1", "10.1.2.3", "::1", "::", "fe80::1%1", "::ffff:192.168.1.1", "2002:7f00:1::"):
        assert is_internal_ip(ip), ip
    for ip in ("8.8.8.8", "172.32.0.1", "2001:4860:4860::8888", "::ffff:8.8.8.8"):
        assert not is_internal_ip(ip), ip
    try:
        is_internal_ip("localhost")
        raise AssertionError("a name is no address")
    except ValueError:
        pass

    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.path)
            self.send_response(302 if self.path == "/go" else 200)
            self.send_header("Location", f"http://127.0.0.1:{inner.server_address[1]}/inner")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *_):
            pass

    outer = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    inner = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    for server in (outer, inner):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    port, inner_port = outer.server_address[1], inner.server_address[1]
    get = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
    guard = ConnectGuard([("localhost", port)])
    try:
        guard.start()
        # The proxy's endpoint passes, also by its address; a redirect from it does not.
        assert get(f"http://127.0.0.1:{port}/ok", timeout=10).status == 200
        try:
            get(f"http://127.0.0.1:{port}/go", timeout=10)
            raise AssertionError("a redirect to an internal address was followed")
        except OSError as e:
            assert "private or local address" in str(e), e
        assert guard.refused == [f"127.0.0.1 port {inner_port}"], guard.refused
        assert f"127.0.0.1 port {inner_port}" in guard.why()
        with socket.socket() as s:
            for address in (("127.0.0.1", inner_port), ("localhost", inner_port)):
                try:
                    s.connect_ex(address)
                    raise AssertionError(f"{address} was not refused")
                except PermissionError:
                    pass
        try:
            subprocess.run([sys.executable, "-I", "-c", "pass"], check=False)
            raise AssertionError("a program was started")
        except PermissionError as e:
            assert "starts no other program" in str(e), e
    finally:
        ConnectGuard.active = None
        for server in (outer, inner):
            server.shutdown()
            server.server_close()
    assert seen == ["/ok", "/go"], seen

    saved = dict(os.environ)
    try:
        for k in list(os.environ):
            if k.lower().endswith("_proxy"):
                del os.environ[k]
        os.environ.update(HTTP_PROXY="proxy.lan:3128", HTTPS_PROXY="http://u:p@10.0.0.2", ALL_PROXY="socks5://[::1]",
                          NO_PROXY="a.lan")
        assert sorted(proxy_endpoints()) == [("10.0.0.2", 80), ("::1", 1080), ("proxy.lan", 3128)], proxy_endpoints()
    finally:
        os.environ.clear()
        os.environ.update(saved)


def self_test_events() -> None:
    """An event is one line the service can read, whatever a site reports."""
    import contextlib
    import io

    def no_constant(c):
        raise ValueError(f"bare {c} in an event")

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        event("fetched", file=Path("video.mp4"), duration=float("nan"), rates=[1.5, float("inf")],
              title="cat \ud83d", uploader="\ude00 x \ud83d y", channel="\ud83d\ude00", id="\ufeffcaf\u00e9",
              more={"\ud83d": float("-inf")})
    text = buf.getvalue()
    assert text.startswith("\n@import ") and text.count("\n") == 2, text
    # json.loads takes half a surrogate pair, the service does not: compared by value.
    assert json.loads(text.split(" ", 1)[1], parse_constant=no_constant) == {
        "event": "fetched", "file": "video.mp4", "duration": None, "rates": [1.5, None], "title": "cat \ufffd",
        "uploader": "\ufffd x \ufffd y", "channel": "\U0001f600", "id": "\ufeffcaf\u00e9", "more": {"\ufffd": None}}, text
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        log("yt-dlp: cat \ud83d")
    assert buf.getvalue() == "[import_footage] yt-dlp: cat \ufffd\n", buf.getvalue()


def self_test_redactor() -> None:
    secret = "tok/en.AbC+9%3D"
    url = f"https://cdn.example.com/a/v.mp4?sig={secret}&t=3#frag-{secret}"
    r = Redactor(url, "https://cdn.example.com/a/v.mp4")
    assert r(f"cannot read {url}: 404") == "cannot read https://cdn.example.com/a/v.mp4: 404"
    for text in (f"url: /a/v.mp4?sig={secret}&t=3 (x)", "value tok/en.AbC+9= here", f"id {generic_id(url)}",
                 "[generic] en.AbC+9: failed", "https://u:hunter2@other.example/x?sig=tok/en.AbC#z",
                 f"quoted {urllib.parse.quote(secret, safe='')}"):
        got = r(text)
        assert not any(x in got for x in ("AbC", "hunter2")), got
    assert r("to https://u:p@h.example/x?a=b, then") == "to https://h.example/x then", r("to https://u:p@h.example/x?a=b, then")
    info = {"extractor": "generic", "webpage_url": url, "id": generic_id(url), "title": "v", "duration": 3}
    assert site_fields(info, r) == {"title": "v", "uploader": None, "channel": None, "license": None, "duration": 3,
                                    "webpage_url": "https://cdn.example.com/a/v.mp4", "extractor": "generic",
                                    "upload_date": None, "id": "v"}
    # The other extractors that make the ID from the URL, also from a piece of the query after a `/`.
    # `is_site` in Rust has the same rows (`repeats/tests.rs`).
    unknown = ("html5", "HTML5", "generic", "Generic", "generic:quoted-html", "wordpress:playlist",
               "wordpress:mb.miniAudioPlayer", "CamtasiaEmbed", "DetikEmbed", "ElementorEmbed", "PlyrEmbed", "SibnetEmbed")
    for name in (*unknown, "", None):
        assert no_site(name), name
        for page in (url, "https://cdn.example.com/watch.php?token=a/SECRETvalue"):
            info = {"extractor": name, "webpage_url": page, "id": generic_id(page) + "-1", "title": "v"}
            got = site_fields(info, Redactor(page, page.split("?")[0]))
            assert not any(x in str(got) for x in ("AbC", "SECRET", "?")), (name, got)
    for name in unknown:
        assert r(f"[{name}] en.AbC+9-1: failed") == f"[{name}] failed", name
    # The others are sites, also most names that end with `embed`: the ID stays.
    for name in ("youtube", "RumbleEmbed", "tvp:embed", "RedBullEmbed", "telegram:embed", "Viously", "archive.org"):
        assert not no_site(name), name
        info = {"extractor": name, "webpage_url": "https://site.example/v/7", "id": "v7x"}
        assert site_fields(info, r)["id"] == "v7x", name
        assert r(f"[{name}] v7x: failed") == f"[{name}] v7x: failed", name
    # A known site keeps its page URL and ID, and messages name them.
    page = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    r = Redactor(page + "&si=sharetoken1", page)
    info = {"extractor": "youtube", "webpage_url": page, "id": "dQw4w9WgXcQ"}
    assert site_fields(info, r) | info == site_fields(info, r)
    assert r("[youtube] dQw4w9WgXcQ: unavailable (sharetoken1)") == "[youtube] dQw4w9WgXcQ: unavailable (...)"
    # A known site without a page of its own: yt-dlp reports the URL asked for.
    r = Redactor("https://known.example/v/7?token=LONGsecretVALUE&t=12#frag", "https://known.example/v/7")
    for page, kept in (("https://known.example/v/7?token=LONGsecretVALUE&t=12#frag", "https://known.example/v/7"),
                       ("https://known.example/v/7?token=LONGsecretVALUE&t=12", "https://known.example/v/7"),
                       ("https://known.example/watch?id=7#x", "https://known.example/watch?id=7")):
        assert site_fields({"extractor": "known", "webpage_url": page, "id": "7"}, r)["webpage_url"] == kept, page
    # A short value under a name of a secret, and another case; a short ordinary one stays.
    r = Redactor("https://h.example/v.mp4?tok=ab12&t=1234&sig=AbCdEf99", "https://h.example/v.mp4")
    assert r("ab12 1234 abcdef99") == "... 1234 ...", r("ab12 1234 abcdef99")


def self_test() -> int:
    """The pure helpers (no PyAV): sizes, disk-full errors, target planning, events, addresses, redaction."""
    assert scaled_size(1920, 1080, 640) == (640, 360)
    assert scaled_size(1080, 1920, 640) == (360, 640)
    assert scaled_size(3840, 2160, 640) == (640, 360)
    assert scaled_size(640, 480, 640) == (640, 480)
    assert scaled_size(320, 240, 640) == (320, 240)
    assert scaled_size(1920, 1080, 0) == (1920, 1080)
    assert scaled_size(5000, 3, 640) == (640, 1)
    assert is_disk_full(OSError(errno.ENOSPC, "No space left on device"))
    full = OSError(errno.ENOSPC, "x")
    try:
        try:
            raise full
        except OSError as e:
            raise RuntimeError("wrapped") from e
    except RuntimeError as e:
        assert is_disk_full(e)
    win = OSError(22, "There is not enough space on the disk")
    win.winerror = 112
    assert is_disk_full(win)
    assert not is_disk_full(OSError(errno.ENOENT, "missing"))
    assert not is_disk_full(ValueError("x"))
    items = [{"name": "a", "pts": 5.0, "n": 150}, {"name": "b", "pts": 1.5, "n": 45},
             {"name": "c", "pts": None, "n": 9}, {"name": "d", "pts": None, "n": 3}, {"name": "e"}]
    by_pts, by_n = plan_targets(items)
    assert [i["name"] for i in by_pts] == ["b", "a"]
    assert [i["name"] for i in by_n] == ["d", "c"]
    assert tolerance(30) == 0.25 / 30 and tolerance(None) == 0.01 and tolerance(1) == 0.01
    assert embed_dtype("cuda:0", (8, 6)) == "float16" and embed_dtype("cuda:1", (7, 5)) == "float16"
    assert embed_dtype("cuda:0", (6, 1)) == "float32", "Pascal: float16 is slow there"
    assert embed_dtype("mps", None) == "float32" and embed_dtype("cpu", None) == "float32"
    import threading

    where = []

    def job(k):
        where.append(threading.current_thread().name)
        if k == 3:
            raise OSError("cannot identify image file")
        return k * 10

    got = []
    try:
        for v in prefetched([lambda k=k: job(k) for k in range(6)]):
            got.append(v)
    except OSError as e:
        assert str(e) == "cannot identify image file", e
    assert got == [0, 10, 20], got
    assert set(where) == {"embed-prefetch"} and len(where) == 4, where
    gen = prefetched([lambda k=k: k for k in range(50)], depth=2)
    assert next(gen) == 0
    gen.close()
    assert not any(t.name == "embed-prefetch" for t in threading.enumerate()), "the thread stops on close"
    assert list(prefetched([])) == []

    self_test_events()
    self_test_addresses()
    self_test_redactor()

    # QA-105: a playlist is refused before any download; one video is read, then downloaded.
    class StubYdl:
        def __init__(self, probe, full=None):
            self.probe, self.full, self.calls = probe, full, []

        def extract_info(self, url, download=True, process=True):
            self.calls.append((download, process))
            if download:
                return self.full
            return self.probe

    for kind in MANY_VIDEOS:
        ydl = StubYdl({"_type": kind, "entries": iter(())})
        try:
            download_one(ydl, "https://example.com/list")
            raise AssertionError(f"a {kind} was not refused")
        except SystemExit as e:
            assert "is a playlist" in str(e), e
        assert ydl.calls == [(False, False)], ydl.calls
    ydl = StubYdl({"_type": "url", "url": "https://example.com/v"}, {"id": "v", "title": "t"})
    assert download_one(ydl, "https://example.com/v")["id"] == "v"
    assert ydl.calls == [(False, False), (True, True)], ydl.calls
    redirect = StubYdl({"_type": "url"}, {"_type": "playlist", "entries": []})
    try:
        download_one(redirect, "https://example.com/r")
        raise AssertionError("a playlist behind a redirect was not refused")
    except SystemExit as e:
        assert "is a playlist" in str(e), e
    tmp = Path(tempfile.mkdtemp(prefix="import_footage_selftest_"))
    try:
        try:
            from PIL import Image
        except ImportError:
            Image = None
        if Image is not None:
            out = tmp / "x.jpg"
            save_jpeg(Image.new("RGB", (8, 8)), out)
            assert out.is_file() and not (tmp / ".x.jpg.part").exists()
    finally:
        for p in tmp.iterdir():
            p.unlink()
        tmp.rmdir()
    print("[import_footage] self-test passed")
    return 0


def no_plugins() -> None:
    """Call before yt-dlp is imported: it would otherwise run the plugins it finds in the home folder,
    the program's folder and `/etc/yt-dlp*` (on Windows a folder of the current drive that any
    account may create)."""
    os.environ["YTDLP_NO_PLUGINS"] = "1"


def is_internal_v4(packed: bytes) -> bool:
    a, b = packed[0], packed[1]
    return (a in (0, 10, 127) or a >= 224 or (a == 172 and 16 <= b < 32) or (a == 192 and b == 168)
            or (a == 169 and b == 254) or (a == 100 and 64 <= b < 128))


def embedded_v4(packed: bytes) -> bytes | None:
    """The IPv4 address an IPv6 one carries: mapped, translated, compatible, NAT64 or 6to4."""
    if packed[:12] in (b"\0" * 10 + b"\xff\xff", b"\0" * 8 + b"\xff\xff\0\0", b"\0" * 12,
                       b"\0\x64\xff\x9b" + b"\0" * 8):
        return packed[12:]
    return packed[2:6] if packed[:2] == b"\x20\x02" else None


def is_internal_ip(text: str) -> bool:
    """Whether the address `text` is not on the public internet. The twin of `is_internal_ip` in
    src/training/import/source/url.rs (a parity test compares them). ValueError when `text` is not
    an address."""
    packed = ipaddress.ip_address(text.split("%")[0]).packed
    if len(packed) == 4:
        return is_internal_v4(packed)
    first = packed[0] << 8 | packed[1]
    if first & 0xffc0 in (0xfe80, 0xfec0) or first & 0xfe00 == 0xfc00 or first >= 0xff00:
        return True
    # `::` and `::1` carry 0.0.0.0 and 0.0.0.1, which are internal.
    v4 = embedded_v4(packed)
    return v4 is not None and is_internal_v4(v4)


PROXY_PORTS = {"http": 80, "https": 443}


def proxy_endpoints() -> list[tuple[str, int]]:
    """(host, port) of the operator's proxies, from the settings yt-dlp reads."""
    out = []
    for scheme, url in urllib.request.getproxies().items():
        if scheme not in ("http", "https", "all") or not url:
            continue
        try:
            u = urllib.parse.urlsplit(url if "://" in url else "http://" + url.removeprefix("//"))
            host, port = u.hostname, u.port or PROXY_PORTS.get(u.scheme, 1080)
        except ValueError:
            continue
        if host:
            out.append((host, port))
    return out


# Audit events of a connection or a datagram (the address is the second argument), and of another
# program being started.
CONNECT_EVENTS = {"socket.connect", "socket.sendto", "socket.sendmsg"}
PROCESS_EVENTS = {"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.startfile",
                  "pty.spawn", "_winapi.CreateProcess"}


class ConnectGuard:
    """Refuses, for every Python socket of this process, a connection to an internal address, and any
    attempt to start another program, whose connections it could not see. It is an audit hook: that
    sits under every library's own connect code and sees the address that is really used, after the
    DNS lookup and for each redirect and segment. A refusal is an OSError, so libraries handle it
    like a connection that failed. `proxies` are the endpoints that may be internal."""

    active = None
    hooked = False

    def __init__(self, proxies: list[tuple[str, int]]):
        self.proxies = proxies
        self.refused: list[str] = []

    def start(self) -> None:
        if not ConnectGuard.hooked:
            sys.addaudithook(ConnectGuard.hook)
            ConnectGuard.hooked = True
        ConnectGuard.active = self

    @staticmethod
    def hook(name: str, args: tuple) -> None:
        guard = ConnectGuard.active
        if guard is None:
            return
        if name in CONNECT_EVENTS:
            if args[1] is not None:
                guard.check(args[1])
        elif name in PROCESS_EVENTS:
            raise PermissionError(errno.EACCES, "a URL import starts no other program")

    def check(self, address) -> None:
        try:
            host, port = str(address[0]), int(address[1])
            if isinstance(address, tuple) and not is_internal_ip(host):
                return
            if isinstance(address, tuple) and self.is_proxy(host, port):
                return
            where = f"{host} port {port}"
        except (ValueError, TypeError, IndexError):
            # A name (looked up out of sight of this check) or a local socket.
            where = "an unchecked address"
        self.refused.append(where)
        raise PermissionError(errno.EACCES, f"refused to connect to {where}: a private or local address")

    def is_proxy(self, host: str, port: int) -> bool:
        ip = ipaddress.ip_address(host.split("%")[0])
        for name, proxy_port in self.proxies:
            if port != proxy_port:
                continue
            try:
                found = socket.getaddrinfo(name, proxy_port, type=socket.SOCK_STREAM)
            except OSError:
                continue
            if any(ipaddress.ip_address(f[4][0].split("%")[0]) == ip for f in found):
                return True
        return False

    def why(self) -> str:
        """What to add to a failed download's message."""
        if not self.refused:
            return ""
        return (f"; the download led to a private or local address ({self.refused[0]}), which a URL import never "
                "connects to")


URL_TEXT = re.compile(r"""([A-Za-z][A-Za-z0-9+.-]*://)([^\s"'<>]*)""")
QUERY_TEXT = re.compile(r"""\?[^\s"'<>?]*=[^\s"'<>]*""")
# yt-dlp's extractors (lower case) that belong to no site, beside `generic...` and `wordpress:...`: they read a
# player on any page. Exact names, because most others that end with `embed` are sites (`RumbleEmbed`,
# `tvp:embed`). `NO_SITE` in `src/training/import/repeats.rs` is the same list.
NO_SITE = ("html5", "camtasiaembed", "detikembed", "elementorembed", "plyrembed", "sibnetembed")
# Their messages (`no_site`) start with their ID, which can be any piece of a query.
GENERIC_ID_TEXT = re.compile(
    r"\[(generic[^\]\s]*|wordpress:[^\]\s]*|" + "|".join(NO_SITE) + r")\] \S+: ", re.IGNORECASE)


def generic_id(url: str) -> str:
    """The ID yt-dlp's generic extractor gives `url`: its text after the last `/`, up to the last dot, so
    a piece of the query when there is one."""
    return urllib.parse.unquote(os.path.splitext(url.rstrip("/").split("/")[-1])[0])


class Redactor:
    """Takes the secrets of the import's URL out of a text: the URL itself becomes `shown`, every other
    URL loses its user name, query and fragment (a redirect can carry a new signature), and so do the
    URL's query, fragment and longer values wherever they stand alone, in any case. A value under a
    name of a secret (`SECRET_NAME`) counts from 4 characters, any other from 6."""

    SECRET_NAME = re.compile("tok|sig|key|pass|pwd|auth|secret|hash|cred", re.IGNORECASE)

    def __init__(self, url: str, shown: str):
        self.url, self.shown = url, shown
        parts = url.split("#", 1)
        query = parts[0].split("?", 1)[1] if "?" in parts[0] else ""
        found = {query, *parts[1:]}
        if len(parts) > 1 or query:
            found.add(generic_id(url))
        short = set()
        for pair in re.split("[&;]", query):
            name, _, value = pair.rpartition("=")
            (short if len(value) < 6 and self.SECRET_NAME.search(name) else found).add(value)
        found |= {urllib.parse.unquote(f) for f in found} | {urllib.parse.unquote_plus(f) for f in found}
        found |= {urllib.parse.quote(f, safe=safe) for f in found for safe in ("", "/", "/=&")}
        # A known site's video ID is part of `shown`.
        secrets = {f for f in found if len(f) >= 6} | {f for f in short if len(f) >= 4}
        secrets = sorted((f for f in secrets if f not in shown), key=len, reverse=True)
        self.secrets = re.compile("|".join(map(re.escape, secrets)) or r"(?!)", re.IGNORECASE)

    @staticmethod
    def bare(m: re.Match) -> str:
        rest = re.split(r"[?#]", m[2], maxsplit=1)[0]
        host, slash, path = rest.partition("/")
        return m[1] + host.rsplit("@", 1)[-1] + slash + path

    def __call__(self, text: str) -> str:
        pieces = []
        for piece in str(text).split(self.url):
            piece = self.secrets.sub("...", piece)
            piece = GENERIC_ID_TEXT.sub(r"[\1] ", piece)
            pieces.append(QUERY_TEXT.sub("", URL_TEXT.sub(self.bare, piece)))
        return self.shown.join(pieces)


class YdlLog:
    """yt-dlp's warnings and errors as log lines without the URL's secrets."""

    def __init__(self, redact: Redactor):
        self.redact = redact

    def debug(self, _msg: str) -> None:
        pass

    info = debug

    def warning(self, msg: str) -> None:
        log(f"yt-dlp: warning: {self.redact(msg)}")

    def error(self, msg: str) -> None:
        log(f"yt-dlp: {self.redact(msg)}")


# What an unresolved yt-dlp result of more than one video says it is (`_type`).
MANY_VIDEOS = ("playlist", "multi_video")


def download_one(ydl, url: str, download_error=Exception, redact: Redactor | None = None) -> dict:
    """The info of the one video at `url`, downloaded by `ydl` (a `yt_dlp.YoutubeDL`). A playlist
    is refused before anything is downloaded: `process=False` returns the unresolved result at
    once, while `download=False` alone would still resolve every entry, and `noplaylist` only
    covers a video URL that carries a list."""
    redact = redact or Redactor(url, url)
    shown = redact.shown
    guard = ConnectGuard.active
    why = guard.why if guard else str
    try:
        probe = ydl.extract_info(url, download=False, process=False)
    except download_error as e:
        fail(f"yt-dlp could not read {shown}: {redact(e)}{why()}")
    if probe is None:
        fail(f"{shown}: nothing to download (a live stream or a filtered format)")
    if probe.get("_type") in MANY_VIDEOS:
        fail(f"{shown} is a playlist; give the URL of one video")
    try:
        info = ydl.extract_info(url, download=True)
    except download_error as e:
        fail(f"yt-dlp could not download {shown}: {redact(e)}{why()}")
    if info is None:
        fail(f"{shown}: nothing to download (a live stream or a filtered format)")
    # A URL that only redirects to a playlist resolves to one here (at most its first entry was
    # fetched: `playlist_items`).
    if info.get("_type") in MANY_VIDEOS:
        fail(f"{shown} is a playlist; give the URL of one video")
    return info


SITE_FIELDS = ("title", "uploader", "channel", "webpage_url", "extractor", "license", "duration", "upload_date", "id")


def no_site(extractor: str | None) -> bool:
    """Whether yt-dlp's `extractor` belongs to no site: it reads any page (`generic...`, `wordpress:...`,
    `NO_SITE`) and mostly makes the ID from the URL or a file name. `is_site` in
    `src/training/import/repeats.rs` is the same rule."""
    e = (extractor or "").strip().lower()
    return not e or e.startswith(("generic", "wordpress:")) or e in NO_SITE


def site_fields(info: dict, redact: Redactor) -> dict:
    """What the site reports, for the provenance. A site yt-dlp knows keeps its page URL (without the
    fragment) and video ID as they are: they say which video the licence belongs to. Many sites
    report no page of their own, and yt-dlp then gives the URL that was asked for: that one becomes
    `shown`. Without a site (`no_site`) both, and the title, come from the URL, so there they lose its query."""
    keep = {k: info.get(k) for k in SITE_FIELDS}
    page = keep["webpage_url"]
    if isinstance(page, str):
        page = page.split("#", 1)[0]
        keep["webpage_url"] = redact.shown if page == redact.url.split("#", 1)[0] else page
    if no_site(keep["extractor"]):
        keep = {k: redact(v) if isinstance(v, str) else v for k, v in keep.items()}
        page = URL_TEXT.sub(Redactor.bare, info.get("webpage_url") or redact.url)
        keep.update(webpage_url=page, id=generic_id(page))
    return keep


# The protocols yt-dlp downloads itself over http(s). Others start a program (rtmpdump, ffmpeg).
NATIVE_FORMATS = "[protocol~='^(https?|m3u8(_native)?|http_dash_segments)$']"


def native_selector(ydl, spec: str):
    """The format selector `spec` of `ydl`, trying each HLS format's first segment before taking it: only
    its playlist says whether it uses an encryption that needs ffmpeg, and then the next best format
    is taken."""
    select = ydl.build_format_selector(spec)

    def selector(ctx):
        for f in ctx["formats"]:
            if str(f.get("protocol")).startswith("m3u8"):
                f["__needs_testing"] = True
        return select(ctx)

    return selector


def fetch_url(a) -> int:
    try:
        end = fetch_reported(a)
    except SystemExit as e:
        end = e.code
    # Where the test of a format failed, yt-dlp leaves its files, one still open, and Windows removes no open
    # file: the exception and a reference cycle hold it, so only now, with the one gone, can the other be collected.
    gc.collect()
    for left in a.out.glob("tmp*.tmp*"):
        try:
            left.unlink()
        except OSError as e:
            log(f"could not remove yt-dlp's test file {left.name}: {type(e).__name__}")
    if end:
        raise SystemExit(end)
    return 0


def fetch_reported(a) -> int:
    """Downloads the video; every error ends in `fail`, without the URL's secrets."""
    asked = json.loads(a.url_file.read_text(encoding="utf-8"))
    url = asked["url"]
    redact = Redactor(url, asked["shown"])
    no_plugins()
    # curl_cffi connects in C, out of the guard's sight.
    sys.modules["curl_cffi"] = None
    guard = ConnectGuard(proxy_endpoints())
    guard.start()
    try:
        return fetch_with_ytdlp(a, url, redact)
    except Exception as e:  # noqa: BLE001 - a traceback would print the URL
        if is_disk_full(e):
            fail("no space left on device downloading the video")
        fail(f"yt-dlp could not download {redact.shown}: {type(e).__name__}: {redact(e)}{guard.why()}")


def fetch_with_ytdlp(a, url: str, redact: Redactor) -> int:
    import yt_dlp
    from yt_dlp.postprocessor.ffmpeg import FFmpegPostProcessor

    a.out.mkdir(parents=True, exist_ok=True)
    state = {"last": 0.0}

    def hook(d):
        if d.get("status") == "downloading" and time.time() - state["last"] > 2:
            state["last"] = time.time()
            event("progress", bytes=d.get("downloaded_bytes"), total=d.get("total_bytes") or d.get("total_bytes_estimate"))

    h = a.max_height
    n = NATIVE_FORMATS
    spec = f"bv*[height<={h}][ext=mp4]{n}/bv*[height<={h}]{n}/b[height<={h}]{n}/wv*{n}/w{n}"
    # Not there: yt-dlp goes on without ffmpeg. Set for the parts that ask without the options too.
    no_ffmpeg = str(a.out / "no-ffmpeg" / "ffmpeg")
    FFmpegPostProcessor._ffmpeg_location.set(no_ffmpeg)
    log_to = YdlLog(redact)
    opts = {
        "format": spec,
        # Also where yt-dlp tests a format before it downloads: without `paths` that is the system's temp
        # folder, on Windows the working folder.
        "paths": {"home": str(a.out)},
        "outtmpl": "video.%(ext)s",
        "noplaylist": True,
        "playlist_items": "1",
        "max_filesize": a.max_bytes,
        "match_filter": yt_dlp.utils.match_filter_func("!is_live"),
        "quiet": True,
        "no_warnings": False,
        "noprogress": True,
        "progress_hooks": [hook],
        "restrictfilenames": True,
        "writethumbnail": False,
        "cachedir": False,
        "socket_timeout": 30,
        "retries": 3,
        "logger": log_to,
        "external_downloader": "native",
        "ffmpeg_location": no_ffmpeg,
        "fixup": "never",
        "js_runtimes": {},
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.format_selector = native_selector(ydl, spec)
        info = download_one(ydl, url, yt_dlp.utils.DownloadError, redact)
        files = [p for p in a.out.iterdir() if p.is_file() and p.name.startswith("video.") and not p.name.endswith((".part", ".ytdl"))]
        if not files:
            fail(f"{redact.shown}: no file was written (larger than {a.max_bytes // 1_000_000} MB, or no video-only format up to {h} px)")
        event("fetched", file=str(files[0]), size=files[0].stat().st_size, **site_fields(info, redact))
    return 0


def embed_dtype(device: str, capability) -> str:
    """The vision tower's precision on `device`: float16 on a CUDA GPU of compute capability 7.0
    or newer (half the memory; the embeddings are normalized and only compared by cosine), float32
    elsewhere: Pascal cards run float16 at a fraction of their float32 speed, MPS and the CPU gain
    nothing worth the risk."""
    if device.startswith("cuda") and capability is not None and capability[0] >= 7:
        return "float16"
    return "float32"


def prefetched(jobs: list, depth: int = 1):
    """The results of the callables `jobs`, in order, each computed on one background thread up to
    `depth` ahead of the one being used. A job's exception is raised where its result would be
    yielded; leaving the loop early stops the thread (at most the jobs already started finish)."""
    import queue
    import threading

    q = queue.Queue(maxsize=max(1, depth))
    stop = threading.Event()

    def put(item) -> bool:
        while not stop.is_set():
            try:
                q.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def produce() -> None:
        for job in jobs:
            try:
                item = (True, job())
            except BaseException as e:  # noqa: BLE001 - raised on the consumer's thread
                item = (False, e)
            if not put(item) or not item[0]:
                return

    thread = threading.Thread(target=produce, name="embed-prefetch", daemon=True)
    thread.start()
    try:
        for _ in jobs:
            ok, value = q.get()
            if not ok:
                raise value
            yield value
    finally:
        stop.set()
        thread.join()


def embed(a) -> int:
    """Image embeddings with SigLIP 2's vision tower. Only that tower goes to the device (354 MB in
    float32 of the model's 1431 MB; the text tower is never used here and stays on the CPU), in
    `embed_dtype`. It stays on the GPU rather than the CPU: up to 20,000 candidates in batches of
    16 took 27 ms per image on an M1's GPU against 55 ms on its CPU (measured), and a CUDA card is
    much further ahead of a desktop CPU. A thread decodes the next batch and runs the processor on
    it (`prefetched`) while this one is on the device."""
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    paths = [l.strip() for l in a.list.read_text(encoding="utf-8").splitlines() if l.strip()]
    dev = a.device
    if dev == "auto":
        dev = "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(str(a.model))
    model = AutoModel.from_pretrained(str(a.model)).eval()
    cap = torch.cuda.get_device_capability(dev) if dev.startswith("cuda") else None
    dtype = getattr(torch, embed_dtype(dev, cap))
    # Only the vision tower embeds frames (`get_image_features`); the text tower (about 1 GB of
    # SigLIP 2's 1.4 GB) would otherwise sit in RAM for the whole pass (audit RA-081).
    model.text_model = None
    import gc
    gc.collect()
    model.vision_model.to(dev, dtype=dtype)
    event("start", images=len(paths), device=dev, dtype=str(dtype).replace("torch.", ""),
          load_s=round(time.time() - t0, 1))
    dim = None

    def decode(part: list):
        return processor(images=[Image.open(p).convert("RGB") for p in part], return_tensors="pt")

    starts = list(range(0, len(paths), a.batch))
    jobs = [lambda i=i: decode(paths[i:i + a.batch]) for i in starts]
    batches = prefetched(jobs)
    with open(a.out, "wb") as out:
        try:
            for i, inputs in zip(starts, batches):
                inputs = inputs.to(dev)
                inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
                with torch.no_grad():
                    f = model.get_image_features(**inputs)
                f = getattr(f, "pooler_output", f)
                f = torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy().astype("<f4")
                dim = f.shape[1]
                out.write(np.ascontiguousarray(f).tobytes())
                event("progress", done=min(len(paths), i + a.batch), images=len(paths))
        finally:
            batches.close()
    event("done", images=len(paths), dim=dim, seconds=round(time.time() - t0, 1), device=dev)
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-check", action="store_true")
    p.add_argument("--self-test", action="store_true", help="test the pure helpers (no PyAV)")
    sub = p.add_subparsers(dest="cmd")
    e = sub.add_parser("extract")
    e.add_argument("--video", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--select", required=True, help="FFmpeg select expression")
    e.add_argument("--max-frames", type=int, default=2000)
    e.add_argument("--hwaccel", default="auto",
                   help="auto (the platform's hardware decoder when available), off, or a device type")
    e.add_argument("--max-side", type=int, default=0,
                   help="store the frames at most this many px on the long side (0 = full resolution)")
    r = sub.add_parser("frames")
    r.add_argument("--video", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--list", type=Path, required=True, help='JSON: [{"name", "pts", "n"}]')
    r.add_argument("--hwaccel", default="auto")
    f = sub.add_parser("fetch-url")
    f.add_argument("--url-file", type=Path, required=True, help='JSON: {"url", "shown"}')
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--max-bytes", type=int, default=2_000_000_000)
    f.add_argument("--max-height", type=int, default=1080)
    m = sub.add_parser("embed")
    m.add_argument("--list", type=Path, required=True)
    m.add_argument("--model", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--device", default="auto")
    m.add_argument("--batch", type=int, default=16)
    a = p.parse_args()
    if not a.self_check and not a.self_test and not a.cmd:
        p.error("give a command (extract, frames, fetch-url, embed), --self-check or --self-test")
    return a


def main() -> int:
    a = parse_args()
    if a.self_test:
        return self_test()
    if a.self_check:
        return self_check()
    watch_parent()
    if a.cmd == "extract":
        return extract(a)
    if a.cmd == "frames":
        return refetch(a)
    if a.cmd == "fetch-url":
        return fetch_url(a)
    return embed(a)


if __name__ == "__main__":
    sys.exit(main())
