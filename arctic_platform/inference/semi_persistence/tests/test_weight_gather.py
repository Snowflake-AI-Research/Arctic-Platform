"""Unit tests for gathering a sliced weight set from the node-cache daemons.

``semi_persistence/weight_gather.py`` imports only the standard library, so it
is loaded from its file under the name the engine imports, and driven against
fake daemons on localhost: each serves ``/slices?set=`` and byte ranges of the
files it holds, as ``sync_node_cache.py``'s grid does.

Run from the package directory::

    cd arctic_platform/inference/semi_persistence
    python -m pytest tests/test_weight_gather.py -v
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_image_cache_key import _load, se  # noqa: E402

_NAME = "arctic_platform.inference.semi_persistence.weight_gather"
_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "weight_gather.py")
if _NAME not in sys.modules:
    sys.modules[_NAME] = _load(_NAME, _PATH)
wg = sys.modules[_NAME]

SLUG = "GLM-5.3"
WEIGHT_HASH = "c65f56541db7"
REL = f"{SLUG}/weight/{WEIGHT_HASH}"
SET_KEY = f"image-cache/{REL}"


@pytest.fixture(autouse=True)
def _knobs(monkeypatch):
    for name in (wg.MODE_ENV, wg.SERVICE_ENV, wg.CHUNK_ENV, wg.THREADS_ENV,
                 wg.VERIFY_ENV, wg.DIRECT_ENV, wg.DEADLINE_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(wg.CHUNK_ENV, "16Ki")
    monkeypatch.setenv(wg.THREADS_ENV, "8")
    monkeypatch.setattr(wg, "_RETRY_S", 0.0)


def _weight_set(seed: int = 7, count: int = 16) -> dict[str, bytes]:
    rng = random.Random(seed)
    files = {f"rank{i % 2}/shard_{i:04d}.bin": rng.randbytes(rng.randint(20_000, 90_000))
             for i in range(count)}
    files["rank0/weights_meta.json"] = b'{"shards": 8}'
    files["rank1/weights_meta.json"] = b'{"shards": 8}'
    files["rank1/empty.bin"] = b""
    return files


def _manifest(files: dict[str, bytes]) -> bytes:
    return json.dumps({"files": [
        {"path": p, "size_bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
        for p, b in sorted(files.items())]}).encode()


def _write_dir(directory: str, files: dict[str, bytes], keep, marker: str | None,
               digest: str) -> None:
    os.makedirs(directory, exist_ok=True)
    for path, body in files.items():
        if keep(path):
            full = os.path.join(directory, path)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "wb") as handle:
                handle.write(body)
    with open(os.path.join(directory, wg.MANIFEST), "wb") as handle:
        handle.write(_manifest(files))
    held = sorted(p for p in files if keep(p))
    if marker == "whole":
        with open(os.path.join(directory, wg.WHOLE_MARKER), "w") as handle:
            json.dump({"manifest_digest": digest, "verified_at": 2e9}, handle)
    elif marker == "slice":
        with open(os.path.join(directory, wg.SLICE_MARKER), "w") as handle:
            json.dump({"manifest_digest": digest, "factor": 4, "slice": 0,
                       "files": held, "verified_at": 2e9}, handle)


class _Server(ThreadingHTTPServer):
    # The daemon's backlog; the stdlib's 5 resets connections under 8 flows.
    request_queue_size = 256
    daemon_threads = True


class FakeDaemon:
    """One node's daemon: holds *held* of the set and serves it like the grid does."""

    def __init__(self, tmp, name: str, files: dict[str, bytes], held: set[str], *,
                 digest: str | None = None, refuse: bool = False, corrupt: bool = False):
        self.files = files
        self.held = set(held)
        self.digest = digest or wg.parse_manifest(_manifest(files))[1]
        self.refuse = refuse
        self.corrupt = corrupt
        self.requests: list[str] = []
        daemon = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def _send(self, code, body, headers=()):
                self.send_response(code)
                for k, v in headers:
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                daemon.requests.append(self.path)
                url = urllib.parse.urlsplit(self.path)
                if url.path == "/slices":
                    want = urllib.parse.parse_qs(url.query).get("set", [None])[0]
                    info = {"digest": daemon.digest, "whole": False}
                    if want == SET_KEY:
                        info["files"] = sorted(daemon.held)
                    return self._send(200, json.dumps(
                        {"name": name, "sets": {SET_KEY: info}}).encode())
                prefix = f"/image-cache/{REL}/"
                path = urllib.parse.unquote(url.path)
                if not path.startswith(prefix):
                    return self._send(404, b"{}")
                rel = path[len(prefix):]
                if rel == wg.MANIFEST:
                    return self._send(200, _manifest(daemon.files))
                if daemon.refuse or rel not in daemon.held:
                    return self._send(409 if daemon.refuse else 404, b"{}")
                body = daemon.files[rel]
                if daemon.corrupt:
                    body = bytes(b ^ 0xFF for b in body)
                m = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
                start, end = (int(m.group(1)), int(m.group(2)) + 1) if m else (0, len(body))
                self._send(206, body[start:end], [
                    ("Content-Range", f"bytes {start}-{end - 1}/{len(body)}")])

        self.server = _Server(("127.0.0.1", 0), Handler)
        self.addr = f"127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()

    def file_requests(self) -> list[str]:
        return [r for r in self.requests if r.startswith("/image-cache/")
                and not r.endswith(wg.MANIFEST)]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def daemons():
    started: list[FakeDaemon] = []
    yield started
    for d in started:
        d.close()


def _quarters(files: dict[str, bytes]) -> list[set[str]]:
    paths = sorted(files)
    return [set(paths[i::4]) for i in range(4)]


def _check(dest: str, files: dict[str, bytes]) -> None:
    for path, body in files.items():
        with open(os.path.join(dest, path), "rb") as handle:
            assert handle.read() == body, path
    marker = json.load(open(os.path.join(dest, wg.GATHERED_MARKER)))
    assert marker["manifest_digest"] == wg.parse_manifest(_manifest(files))[1]
    assert not os.path.exists(dest + ".incoming")


# --------------------------------------------------------------------------
# The manifest digest is the daemon's
# --------------------------------------------------------------------------


def test_manifest_digest_matches_the_daemon():
    """Pinned to sync_node_cache._manifest_digest on the same manifest.

    Peers are trusted only under an equal digest, so a drift here would make
    every daemon look like it holds another upload.
    """
    raw = json.dumps({"files": [
        {"path": "rank1/shard_0001.bin", "size_bytes": 7, "sha256": "BB" * 32},
        {"path": "rank0/shard_0000.bin", "size_bytes": 5, "sha256": "aa" * 32},
        {"path": "rank0/weights_meta.json", "size_bytes": 2, "sha256": "cc" * 32},
    ]}).encode()
    files, digest = wg.parse_manifest(raw)
    assert digest == "65873a8c113b200b1be1e445ab6592c7edadfd7fbf509311fdf502e3f9020445"
    assert [f.sha256 for f in files][0] == "bb" * 32


# --------------------------------------------------------------------------
# Planning
# --------------------------------------------------------------------------


def test_ranges_balance_bytes_across_holders():
    files = [wg._File(f"f{i}", 100_000 + i * 7_000, "") for i in range(12)]
    holders = {f.path: ["a", "b", "c"] for f in files}
    ranges, load = wg.plan_ranges(files, holders, 16 * 1024)
    assert sum(r.end - r.start for r in ranges) == sum(f.size for f in files)
    assert max(load.values()) - min(load.values()) <= 16 * 1024
    # Every range names only holders of its file, the chosen one first.
    assert all(set(r.holders) == {"a", "b", "c"} for r in ranges)


def test_ranges_follow_each_files_holders():
    files = [wg._File("x", 50_000, ""), wg._File("y", 50_000, "")]
    ranges, load = wg.plan_ranges(files, {"x": ["a"], "y": ["b", "c"]}, 16 * 1024)
    assert {r.holders[0] for r in ranges if r.file.path == "x"} == {"a"}
    assert {r.holders[0] for r in ranges if r.file.path == "y"} == {"b", "c"}
    assert load["a"] == 50_000 and load["b"] + load["c"] == 50_000


# --------------------------------------------------------------------------
# Gathering
# --------------------------------------------------------------------------


def test_gathers_four_slices_from_four_daemons(tmp_path, daemons):
    files = _weight_set()
    for held in _quarters(files):
        daemons.append(FakeDaemon(tmp_path, f"n{len(daemons)}", files, held))
    dest = str(tmp_path / "cache" / ".weights" / REL)
    stats = wg.gather_weights(str(tmp_path / "absent"), REL, dest,
                              [d.addr for d in daemons])
    _check(dest, files)
    assert stats.local_bytes == 0 and stats.peer_bytes == stats.total_bytes
    assert stats.holders == 4 and stats.failed_peers == 0 and not stats.reused
    assert all(d.file_requests() for d in daemons)


def test_local_slice_is_copied_and_the_rest_fetched(tmp_path, daemons):
    files = _weight_set()
    quarters = _quarters(files)
    digest = wg.parse_manifest(_manifest(files))[1]
    mirror = str(tmp_path / "mirror" / REL)
    _write_dir(mirror, files, lambda p: p in quarters[0], "slice", digest)
    for held in quarters:
        daemons.append(FakeDaemon(tmp_path, f"n{len(daemons)}", files, held))
    dest = str(tmp_path / "cache" / ".weights" / REL)
    stats = wg.gather_weights(mirror, REL, dest, [d.addr for d in daemons])
    _check(dest, files)
    assert stats.local_bytes == sum(len(files[p]) for p in quarters[0])
    assert not daemons[0].file_requests()


def test_local_files_not_vouched_for_are_fetched(tmp_path, daemons):
    """A preallocated file of full size is not a verified one."""
    files = _weight_set()
    quarters = _quarters(files)
    digest = wg.parse_manifest(_manifest(files))[1]
    mirror = str(tmp_path / "mirror" / REL)
    _write_dir(mirror, files, lambda p: p in quarters[0], "slice", digest)
    stray = sorted(quarters[1])[0]
    with open(os.path.join(mirror, stray), "wb") as handle:
        handle.write(b"\0" * len(files[stray]))
    for held in quarters:
        daemons.append(FakeDaemon(tmp_path, f"n{len(daemons)}", files, held))
    dest = str(tmp_path / "cache" / ".weights" / REL)
    wg.gather_weights(mirror, REL, dest, [d.addr for d in daemons])
    _check(dest, files)


def test_a_refusing_holder_hands_its_ranges_to_the_next(tmp_path, daemons):
    files = _weight_set()
    paths = set(files)
    daemons.append(FakeDaemon(tmp_path, "bad", files, paths, refuse=True))
    daemons.append(FakeDaemon(tmp_path, "good", files, paths))
    dest = str(tmp_path / "cache" / ".weights" / REL)
    stats = wg.gather_weights(str(tmp_path / "absent"), REL, dest,
                              [d.addr for d in daemons])
    _check(dest, files)
    assert stats.failed_peers == 1


def test_a_file_on_no_daemon_is_a_miss(tmp_path, daemons):
    files = _weight_set()
    quarters = _quarters(files)
    for held in quarters[:3]:
        daemons.append(FakeDaemon(tmp_path, f"n{len(daemons)}", files, held))
    dest = str(tmp_path / "cache" / ".weights" / REL)
    with pytest.raises(wg.Unavailable, match="on no reachable daemon"):
        wg.gather_weights(str(tmp_path / "absent"), REL, dest, [d.addr for d in daemons])
    assert not os.path.exists(dest) and not os.path.exists(dest + ".incoming")


def test_a_daemon_under_another_manifest_is_not_a_holder(tmp_path, daemons):
    files = _weight_set()
    quarters = _quarters(files)
    for i, held in enumerate(quarters):
        daemons.append(FakeDaemon(tmp_path, f"n{i}", files, held,
                                  digest="0" * 64 if i == 2 else None))
    dest = str(tmp_path / "cache" / ".weights" / REL)
    with pytest.raises(wg.Unavailable):
        wg.gather_weights(str(tmp_path / "absent"), REL, dest, [d.addr for d in daemons])
    assert not daemons[2].file_requests()


def test_sha256_mode_catches_a_corrupting_holder(tmp_path, daemons, monkeypatch):
    files = _weight_set()
    daemons.append(FakeDaemon(tmp_path, "n0", files, set(files), corrupt=True))
    dest = str(tmp_path / "cache" / ".weights" / REL)
    monkeypatch.setenv(wg.VERIFY_ENV, "sha256")
    with pytest.raises(RuntimeError, match="sha256"):
        wg.gather_weights(str(tmp_path / "absent"), REL, dest, [daemons[0].addr])
    assert not os.path.exists(dest)


def test_a_second_gather_in_the_pod_reuses_the_first(tmp_path, daemons):
    files = _weight_set()
    daemons.append(FakeDaemon(tmp_path, "n0", files, set(files)))
    dest = str(tmp_path / "cache" / ".weights" / REL)
    wg.gather_weights(str(tmp_path / "absent"), REL, dest, [daemons[0].addr])
    before = len(daemons[0].file_requests())
    stats = wg.gather_weights(str(tmp_path / "absent"), REL, dest, [daemons[0].addr])
    assert stats.reused and len(daemons[0].file_requests()) == before


def test_replicas_gathering_together_gather_once(tmp_path, daemons):
    files = _weight_set()
    daemons.append(FakeDaemon(tmp_path, "n0", files, set(files)))
    dest = str(tmp_path / "cache" / ".weights" / REL)
    results = []

    def one():
        results.append(wg.gather_weights(str(tmp_path / "absent"), REL, dest,
                                         [daemons[0].addr]))

    threads = [threading.Thread(target=one) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(r.reused for r in results) == [False, True, True]
    _check(dest, files)


# --------------------------------------------------------------------------
# The engine reads the gathered set
# --------------------------------------------------------------------------


def _engine_env(tmp_path, monkeypatch, daemons):
    source = tmp_path / "mirror"
    cache = tmp_path / "cache"
    monkeypatch.setenv(se._IMAGE_SOURCE_ENV, str(source))
    monkeypatch.setenv(se._IMAGE_CACHE_ENV, str(cache))
    monkeypatch.setenv(wg.SERVICE_ENV, ",".join(d.addr for d in daemons))
    model_dir = cache / "cfg_env"
    model_dir.mkdir(parents=True)
    return str(source / SLUG / se._WEIGHT_DIR), str(model_dir), str(cache)


def test_engine_gathers_a_sliced_set_and_reads_it_from_the_cache(
        tmp_path, monkeypatch, daemons):
    files = _weight_set()
    quarters = _quarters(files)
    digest = wg.parse_manifest(_manifest(files))[1]
    for held in quarters:
        daemons.append(FakeDaemon(tmp_path, f"n{len(daemons)}", files, held))
    weight_root, model_dir, cache = _engine_env(tmp_path, monkeypatch, daemons)
    _write_dir(os.path.join(weight_root, WEIGHT_HASH), files,
               lambda p: p in quarters[1], "slice", digest)
    monkeypatch.setenv(wg.MODE_ENV, "peers")
    got = se._weights_dir_for_restore(model_dir, weight_root, WEIGHT_HASH)
    assert got == os.path.join(cache, se._GATHERED_WEIGHTS_DIR, REL)
    _check(got, files)


def test_engine_reads_a_whole_verified_mirror_in_place(tmp_path, monkeypatch, daemons):
    files = _weight_set()
    digest = wg.parse_manifest(_manifest(files))[1]
    daemons.append(FakeDaemon(tmp_path, "n0", files, set(files)))
    weight_root, model_dir, _ = _engine_env(tmp_path, monkeypatch, daemons)
    _write_dir(os.path.join(weight_root, WEIGHT_HASH), files, lambda p: True, "whole", digest)
    for dirpath, _, names in os.walk(os.path.join(weight_root, WEIGHT_HASH)):
        for name in names:
            os.utime(os.path.join(dirpath, name), (1e9, 1e9))
    monkeypatch.setenv(wg.MODE_ENV, "peers")
    got = se._weights_dir_for_restore(model_dir, weight_root, WEIGHT_HASH)
    assert got == os.path.join(weight_root, WEIGHT_HASH)
    assert not daemons[0].requests


def test_engine_without_the_knob_does_not_gather(tmp_path, monkeypatch, daemons):
    files = _weight_set()
    quarters = _quarters(files)
    digest = wg.parse_manifest(_manifest(files))[1]
    daemons.append(FakeDaemon(tmp_path, "n0", files, set(files)))
    weight_root, model_dir, _ = _engine_env(tmp_path, monkeypatch, daemons)
    _write_dir(os.path.join(weight_root, WEIGHT_HASH), files,
               lambda p: p in quarters[0], "slice", digest)
    assert se._weights_dir_for_restore(model_dir, weight_root, WEIGHT_HASH) is None
    assert not daemons[0].requests


def test_engine_cold_starts_when_the_gather_misses(tmp_path, monkeypatch, daemons):
    files = _weight_set()
    quarters = _quarters(files)
    daemons.append(FakeDaemon(tmp_path, "n0", files, quarters[0]))
    weight_root, model_dir, _ = _engine_env(tmp_path, monkeypatch, daemons)
    monkeypatch.setenv(wg.MODE_ENV, "peers")
    assert se._weights_dir_for_restore(model_dir, weight_root, WEIGHT_HASH) is None


def _sliced_mirror(tmp_path, monkeypatch, daemons):
    """A mirror holding one quarter of the set, and three daemons holding the rest."""
    files = _weight_set()
    quarters = _quarters(files)
    digest = wg.parse_manifest(_manifest(files))[1]
    for held in quarters[1:]:
        daemons.append(FakeDaemon(tmp_path, f"n{len(daemons)}", files, held))
    weight_root, model_dir, cache = _engine_env(tmp_path, monkeypatch, daemons)
    _write_dir(os.path.join(weight_root, WEIGHT_HASH), files,
               lambda p: p in quarters[0], "slice", digest)
    return files, weight_root, model_dir, cache


def test_a_skeleton_over_a_sliced_set_is_restorable_by_gathering(
        tmp_path, monkeypatch, daemons):
    """The materialize gate, before the skeleton copy, gathers; the restore reuses it."""
    files, weight_root, model_dir, cache = _sliced_mirror(tmp_path, monkeypatch, daemons)
    monkeypatch.setenv(wg.MODE_ENV, "peers")
    assert se._weights_restorable("<skeleton>", weight_root, WEIGHT_HASH)
    fetched = sum(len(d.file_requests()) for d in daemons)
    assert fetched
    got = se._weights_dir_for_restore(model_dir, weight_root, WEIGHT_HASH)
    assert got == os.path.join(cache, se._GATHERED_WEIGHTS_DIR, REL)
    assert sum(len(d.file_requests()) for d in daemons) == fetched
    _check(got, files)


def test_a_skeleton_over_a_sliced_set_is_a_miss_without_the_knob(
        tmp_path, monkeypatch, daemons):
    _, weight_root, _, _ = _sliced_mirror(tmp_path, monkeypatch, daemons)
    assert not se._weights_restorable("<skeleton>", weight_root, WEIGHT_HASH)
    assert not any(d.requests for d in daemons)


def test_a_skeleton_whose_set_cannot_be_gathered_is_a_miss(
        tmp_path, monkeypatch, daemons):
    _, weight_root, _, _ = _sliced_mirror(tmp_path, monkeypatch, daemons)
    daemons.pop().close()
    monkeypatch.setenv(wg.MODE_ENV, "peers")
    assert not se._weights_restorable("<skeleton>", weight_root, WEIGHT_HASH)
