"""Private immutable-asset bridge to bounded, offline media subprocesses."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import signal
import stat
import subprocess
import sys
import threading

from learning_os.hoj.auth import check_deadline, now_ms
from learning_os.hoj.contracts import ServiceError, VideoAsset, VideoSlice
from learning_os.hoj.video_text import MAX_VIDEO_MS, VideoText

ENGINE = "faster-whisper-cpu-int8-v1"
_FAILURES = {"VIDEO_INVALID", "VIDEO_NO_AUDIO", "VIDEO_UNSUPPORTED_CODEC", "VIDEO_DURATION_LIMIT",
             "VIDEO_RESOURCE_LIMIT", "VIDEO_INVALID_SLICE"}
_MODEL_FILES = ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")


def snapshot(value) -> tuple:
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _number(value, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError()
    return value


def _read_line_with_timeout(stream, timeout_s: float, max_bytes: int = 131072) -> bytes:
    result_queue: queue.Queue = queue.Queue(maxsize=1)

    def _reader():
        try:
            data = stream.readline(max_bytes + 1)
            result_queue.put(("ok", data))
        except Exception as error:
            result_queue.put(("err", error))

    thread = threading.Thread(target=_reader, daemon=True)
    thread.start()
    try:
        kind, payload = result_queue.get(timeout=max(0.001, timeout_s))
    except queue.Empty:
        raise TimeoutError() from None
    if kind == "err":
        raise payload
    return payload


@dataclass
class _ResidentSession:
    task_key: tuple
    fd: int
    path: Path
    source_identity: tuple
    model_hash: str
    model_state: tuple
    child: object
    last_used_ms: int


class VideoExtractor:
    def __init__(self, assets: Path | None = None, model: Path | None = None):
        self.assets, self.model = assets, model
        self._lock = threading.Lock()
        self._session: _ResidentSession | None = None
        self._idle_timeout_ms = 120_000

    @classmethod
    def from_env(cls):
        assets, model = os.environ.get("HOJ_RAG_MEDIA_DIR"), os.environ.get("HOJ_RAG_ASR_MODEL_PATH")
        return cls(Path(assets).resolve() if assets else None, Path(model).resolve() if model else None)

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def _kill_child(self, child) -> None:
        try:
            os.killpg(child.pid, getattr(signal, "SIGKILL", 9))
        except (ProcessLookupError, OSError, AttributeError):
            pass

    def _close_locked(self) -> None:
        session = self._session
        self._session = None
        if session is None:
            return
        child = session.child
        try:
            if child.poll() is None and child.stdin is not None:
                try:
                    child.stdin.write(b'{"action":"close"}\n')
                    child.stdin.flush()
                except (BrokenPipeError, OSError, ValueError):
                    pass
            if child.stdin is not None:
                try:
                    child.stdin.close()
                except OSError:
                    pass
            if child.poll() is None:
                try:
                    child.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    self._kill_child(child)
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
            self._kill_child(child)
        finally:
            if child.stdout is not None:
                try:
                    child.stdout.close()
                except OSError:
                    pass
            try:
                os.close(session.fd)
            except OSError:
                pass

    def _model_stat(self) -> tuple[list[Path], tuple]:
        if self.model is None or not self.model.is_dir():
            raise ServiceError(503, "VIDEO_ASR_UNAVAILABLE")
        try:
            paths = [self.model / name for name in _MODEL_FILES]
            stats = []
            for p in paths:
                st = p.stat()
                if not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
                    raise ValueError()
                stats.append(snapshot(st))
            return paths, tuple(stats)
        except (OSError, ValueError):
            raise ServiceError(503, "VIDEO_ASR_UNAVAILABLE") from None

    def _worker_env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k.upper() in {"PATH", "SYSTEMROOT", "TEMP", "TMP", "PYTHONPATH"}}
        env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_HUB_DISABLE_TELEMETRY="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
        return env

    def _spawn_resident(self, init_body: dict, fd: int, deadline: int):
        check_deadline(deadline)
        timeout = max(0.001, min(25, (deadline - now_ms()) / 1000))
        try:
            child = subprocess.Popen([sys.executable, "-m", "learning_os.hoj.video_worker", "--resident"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     pass_fds=(fd,), env=self._worker_env(), start_new_session=True)
        except OSError:
            raise ServiceError(503, "VIDEO_RUNTIME_UNAVAILABLE") from None
        try:
            child.stdin.write(json.dumps(init_body, separators=(",", ":")).encode("utf-8") + b"\n")
            child.stdin.flush()
            ack_raw = _read_line_with_timeout(child.stdout, timeout, max_bytes=4096)
            if not ack_raw:
                raise ServiceError(400, "VIDEO_RESOURCE_LIMIT")
            ack = json.loads(ack_raw)
            if isinstance(ack, dict) and set(ack) == {"code"}:
                code = ack["code"]
                if code in _FAILURES:
                    raise ServiceError(400, code)
                if code in {"VIDEO_RUNTIME_UNAVAILABLE", "VIDEO_ASR_FAILED"}:
                    raise ServiceError(503, code)
                raise ServiceError(502, "INVALID_VIDEO_RESULT")
            if not isinstance(ack, dict) or ack.get("ready") is not True:
                raise ServiceError(502, "INVALID_VIDEO_RESULT")
            return child
        except ServiceError:
            self._kill_child(child)
            self._cleanup_child(child)
            raise
        except Exception:
            self._kill_child(child)
            self._cleanup_child(child)
            raise ServiceError(400, "VIDEO_RESOURCE_LIMIT") from None

    def _cleanup_child(self, child) -> None:
        try:
            if child.poll() is None:
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            for pipe in (child.stdin, child.stdout):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass

    def _exchange_slice(self, session: _ResidentSession, slice_body: dict, deadline: int) -> bytes:
        check_deadline(deadline)
        timeout = max(0.001, min(95, (deadline - now_ms()) / 1000))
        child = session.child
        try:
            child.stdin.write(json.dumps(slice_body, separators=(",", ":")).encode("utf-8") + b"\n")
            child.stdin.flush()
            raw = _read_line_with_timeout(child.stdout, timeout, max_bytes=131072)
            if not raw:
                raise ServiceError(400, "VIDEO_RESOURCE_LIMIT")
            return raw
        except ServiceError:
            raise
        except Exception:
            raise ServiceError(400, "VIDEO_RESOURCE_LIMIT") from None

    def _extract_slice(self, request: VideoSlice, deadline: int) -> dict:
        check_deadline(deadline)
        if not sys.platform.startswith("linux"):
            raise ServiceError(503, "VIDEO_RUNTIME_UNAVAILABLE")
        if self.assets is None or not self.assets.is_dir():
            raise ServiceError(503, "VIDEO_ASSETS_UNAVAILABLE")
        if self.model is None or not self.model.is_dir():
            raise ServiceError(503, "VIDEO_ASR_UNAVAILABLE")
        path = self.assets / (request.assetId + ".bin")
        task_key = (request.assetId, request.sourceHash, request.byteLength, str(self.model))
        with self._lock:
            session = self._session
            reusable = (
                session is not None
                and session.task_key == task_key
                and request.startMs > 0
                and session.child.poll() is None
                and (now_ms() - session.last_used_ms) <= self._idle_timeout_ms
            )
            if reusable:
                if request.expectedModelHash is not None and request.expectedModelHash != session.model_hash:
                    self._close_locked()
                    raise ServiceError(409, "VIDEO_MODEL_CHANGED")
                try:
                    source_ok = (snapshot(os.fstat(session.fd)) == session.source_identity
                                 and snapshot(session.path.stat(follow_symlinks=False)) == session.source_identity)
                except OSError:
                    source_ok = False
                if not source_ok:
                    self._close_locked()
                    raise ServiceError(409, "VIDEO_SOURCE_CHANGED")
                try:
                    _, current_model_state = self._model_stat()
                except ServiceError:
                    self._close_locked()
                    raise
                if current_model_state != session.model_state:
                    self._close_locked()
                    raise ServiceError(409, "VIDEO_MODEL_CHANGED")
            else:
                self._close_locked()
                model_hash = self.model_hash(deadline)
                _, model_state = self._model_stat()
                if request.expectedModelHash is not None and request.expectedModelHash != model_hash:
                    raise ServiceError(409, "VIDEO_MODEL_CHANGED")
                fd = None
                try:
                    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
                    state = os.fstat(fd)
                    identity = snapshot(state)
                    if not stat.S_ISREG(state.st_mode) or state.st_size != request.byteLength:
                        raise ServiceError(409, "VIDEO_SOURCE_CHANGED")
                    if (self.source_hash(fd, request.byteLength, deadline) != request.sourceHash
                            or snapshot(os.fstat(fd)) != identity
                            or snapshot(path.stat(follow_symlinks=False)) != identity):
                        raise ServiceError(409, "VIDEO_SOURCE_CHANGED")
                    init_body = {
                        "action": "init",
                        "sourceFd": fd,
                        "assetId": request.assetId,
                        "sourceHash": request.sourceHash,
                        "byteLength": request.byteLength,
                        "modelPath": str(self.model),
                        "modelHash": model_hash,
                    }
                    child = self._spawn_resident(init_body, fd, deadline)
                    session = _ResidentSession(
                        task_key=task_key,
                        fd=fd,
                        path=path,
                        source_identity=identity,
                        model_hash=model_hash,
                        model_state=model_state,
                        child=child,
                        last_used_ms=now_ms(),
                    )
                    self._session = session
                    fd = None
                except FileNotFoundError:
                    raise ServiceError(404, "VIDEO_ASSET_MISSING") from None
                except ServiceError:
                    raise
                except OSError:
                    raise ServiceError(409, "VIDEO_SOURCE_CHANGED") from None
                finally:
                    if fd is not None:
                        os.close(fd)

            slice_body = request.model_dump() | {"action": "transcribe"}
            try:
                raw = self._exchange_slice(session, slice_body, deadline)
                result = self.validate(raw, request, session.model_hash)
            except Exception:
                self._close_locked()
                raise
            session.last_used_ms = now_ms()
            if result["endMs"] == result["durationMs"]:
                self._close_locked()
            check_deadline(deadline)
            return result

    @contextmanager
    def source(self, request: VideoAsset, deadline: int):
        if not sys.platform.startswith("linux"):
            raise ServiceError(503, "VIDEO_RUNTIME_UNAVAILABLE")
        if self.assets is None or not self.assets.is_dir():
            raise ServiceError(503, "VIDEO_ASSETS_UNAVAILABLE")
        path = self.assets / (request.assetId + ".bin")
        fd = None
        try:
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            state = os.fstat(fd)
            identity = snapshot(state)
            if not stat.S_ISREG(state.st_mode) or state.st_size != request.byteLength:
                raise ServiceError(409, "VIDEO_SOURCE_CHANGED")
            # Even nanosecond stat fields can collide within one kernel tick.
            # A previous hash under matching metadata cannot authorize new IO.
            if (self.source_hash(fd, request.byteLength, deadline) != request.sourceHash
                    or snapshot(os.fstat(fd)) != identity
                    or snapshot(path.stat(follow_symlinks=False)) != identity):
                raise ServiceError(409, "VIDEO_SOURCE_CHANGED")
            check_deadline(deadline)
            yield fd
            if snapshot(os.fstat(fd)) != identity or snapshot(path.stat(follow_symlinks=False)) != identity:
                raise ServiceError(409, "VIDEO_SOURCE_CHANGED")
            if (self.source_hash(fd, request.byteLength, deadline) != request.sourceHash
                    or snapshot(os.fstat(fd)) != identity
                    or snapshot(path.stat(follow_symlinks=False)) != identity):
                raise ServiceError(409, "VIDEO_SOURCE_CHANGED")
        except FileNotFoundError:
            raise ServiceError(404, "VIDEO_ASSET_MISSING") from None
        except OSError:
            raise ServiceError(409, "VIDEO_SOURCE_CHANGED") from None
        finally:
            if fd is not None:
                os.close(fd)

    @staticmethod
    def source_hash(fd: int, length: int, deadline: int) -> str:
        # dup() shares its offset with the worker's descriptor. Always rewind,
        # and read at most the declared bytes plus one overflow byte.
        os.lseek(fd, 0, os.SEEK_SET)
        digest, remaining = hashlib.sha256(), length
        with os.fdopen(os.dup(fd), "rb") as stream:
            while remaining:
                check_deadline(deadline)
                chunk = stream.read(min(1048576, remaining))
                if not chunk:
                    raise ServiceError(409, "VIDEO_SOURCE_CHANGED")
                digest.update(chunk)
                remaining -= len(chunk)
            check_deadline(deadline)
            if stream.read(1):
                raise ServiceError(409, "VIDEO_SOURCE_CHANGED")
        os.lseek(fd, 0, os.SEEK_SET)
        return digest.hexdigest()

    def model_hash(self, deadline: int) -> str:
        if self.model is None or not self.model.is_dir():
            raise ServiceError(503, "VIDEO_ASR_UNAVAILABLE")
        try:
            paths = [self.model / name for name in _MODEL_FILES]
            state = tuple(snapshot(p.stat()) for p in paths)
            digest = hashlib.sha256()
            for path in paths:
                if not path.is_file() or path.stat().st_size <= 0:
                    raise ValueError()
                digest.update((path.name + "\n" + str(path.stat().st_size) + "\n").encode("ascii"))
                with path.open("rb") as source:
                    while chunk := source.read(1048576):
                        check_deadline(deadline)
                        digest.update(chunk)
            if tuple(snapshot(p.stat()) for p in paths) != state:
                raise ServiceError(409, "VIDEO_MODEL_CHANGED")
            return digest.hexdigest()
        except (OSError, ValueError):
            raise ServiceError(503, "VIDEO_ASR_UNAVAILABLE") from None

    def extract(self, request: VideoAsset, deadline: int) -> dict:
        check_deadline(deadline)
        if isinstance(request, VideoSlice):
            return self._extract_slice(request, deadline)
        with self.source(request, deadline) as fd:
            body = request.model_dump() | {"action": "probe", "sourceFd": fd}
            raw = self.run(body, fd, deadline, False)
            result = self.validate(raw, request, None)
        check_deadline(deadline)
        return result

    def run(self, body, fd, deadline, transcribe):
        env = self._worker_env()
        check_deadline(deadline)
        timeout = max(.001, min(95 if transcribe else 25, (deadline-now_ms())/1000))
        try:
            child = subprocess.Popen([sys.executable,"-m","learning_os.hoj.video_worker"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, pass_fds=(fd,), env=env, start_new_session=True)
        except OSError:
            raise ServiceError(503, "VIDEO_RUNTIME_UNAVAILABLE") from None
        def kill():
            try:
                os.killpg(child.pid, getattr(signal,"SIGKILL",9))
            except ProcessLookupError:
                pass
        try:
            try:
                output,_ = child.communicate(json.dumps(body,separators=(",",":")).encode(),timeout=timeout)
            except subprocess.TimeoutExpired:
                kill()
                child.communicate()
                raise ServiceError(400,"VIDEO_RESOURCE_LIMIT") from None
        finally:
            if child.poll() is None:
                kill()
                child.wait(timeout=5)
            kill()
            for pipe in (child.stdin,child.stdout):
                if pipe is not None:pipe.close()
        if child.returncode != 0:
            raise ServiceError(400,"VIDEO_RESOURCE_LIMIT")
        return output

    def validate(self, raw, request, model_hash):
        try:
            if len(raw) > 131072:
                raise ValueError()
            def unique(pairs):
                result = {}
                for k,v in pairs:
                    if k in result:raise ValueError()
                    result[k]=v
                return result
            body = json.loads(raw,object_pairs_hook=unique)
            if isinstance(body,dict) and set(body)=={"code"}:
                if body["code"] in _FAILURES:raise ServiceError(400,body["code"])
                if body["code"] in {"VIDEO_RUNTIME_UNAVAILABLE","VIDEO_ASR_FAILED"}:raise ServiceError(503,body["code"])
                raise ValueError()
            for field in ("assetId","sourceHash","byteLength"):
                if type(body[field]) is not type(getattr(request,field)) or body[field]!=getattr(request,field):raise ValueError()
            duration = _number(body["durationMs"],1,MAX_VIDEO_MS)
            if isinstance(request,VideoSlice):
                if set(body)!={"assetId","sourceHash","byteLength","startMs","endMs","durationMs","language","segments","engine","modelHash"}:raise ValueError()
                if (type(body["startMs"]) is not int or type(body["endMs"]) is not int
                        or body["startMs"]!=request.startMs or body["endMs"]!=request.endMs or request.endMs>duration
                        or body["engine"]!=ENGINE or body["modelHash"]!=model_hash
                        or not isinstance(body["language"],str) or not re.fullmatch(r"[a-z]{2,3}",body["language"])
                        or not isinstance(body["segments"],list) or len(body["segments"])>200):raise ValueError()
                if body["segments"]:
                    speech=VideoText.parse(json.dumps({"schema":1,"durationMs":duration,"segments":body["segments"]},ensure_ascii=False))
                    if (speech.segments[0].start<request.startMs or speech.segments[-1].end>request.endMs
                            or sum(len(s.text) for s in speech.segments)>20000):raise ValueError()
            else:
                if set(body)!={"assetId","sourceHash","byteLength","durationMs","mime","width","height","videoCodec","audioCodec","audioIndex"}:raise ValueError()
                width,height=_number(body["width"],1,4096),_number(body["height"],1,2304)
                _number(body["audioIndex"],0,31)
                if width*height>9437184:raise ValueError()
                if not ((body["mime"]=="video/mp4" and body["videoCodec"]=="h264" and body["audioCodec"]=="aac")
                        or (body["mime"]=="video/webm" and body["videoCodec"] in {"vp8","vp9","av1"} and body["audioCodec"] in {"opus","vorbis"})):raise ValueError()
            return body
        except (ValueError,TypeError,KeyError,RecursionError):
            raise ServiceError(502,"INVALID_VIDEO_RESULT") from None
