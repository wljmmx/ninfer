"""Process supervisor for ``strata-dsv41 --serve``.

One engine process owns the CUDA context, weights, KV state and the
conversation slots.  The wrapper keeps exactly that boundary:

* a reader thread parses the line protocol and routes T/DONE/ERR by rid;
* a supervisor thread owns spawn, READY waits, crash detection, bounded
  exponential-backoff restarts and graceful QUIT;
* a bounded semaphore matches ``--parallel N`` so at most N GEN commands are
  outstanding; additional HTTP requests queue in the service;
* client disconnect (or shutdown) sends STOP [rid], then waits for the terminal
  DONE before releasing its permit.
"""

from __future__ import annotations

import logging
import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass, field

from .errors import EngineUnavailable, RequestCancelled
from .protocol import EngineEvent, parse_line, parse_ready, parse_stat
from . import winjob

LOGGER = logging.getLogger(__name__)


@dataclass
class GenerationParams:
    max_new: int
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    seed: int | None = None
    penalty_last_n: int | None = None
    penalty_repeat: float | None = None
    penalty_freq: float | None = None
    penalty_present: float | None = None

    def command_fields(self) -> str:
        fields = [str(int(self.max_new))]
        if self.temperature is not None:
            fields.append("temperature=" + _float_text(self.temperature))
        if self.top_p is not None:
            fields.append("top_p=" + _float_text(self.top_p))
        if self.top_k is not None:
            fields.append("top_k=" + str(int(self.top_k)))
        if self.min_p is not None:
            fields.append("min_p=" + _float_text(self.min_p))
        if self.seed is not None:
            fields.append("seed=" + str(int(self.seed) & ((1 << 64) - 1)))
        if self.penalty_last_n is not None:
            fields.append("penalty_last_n=" + str(int(self.penalty_last_n)))
        if self.penalty_repeat is not None:
            fields.append("penalty_repeat=" + _float_text(self.penalty_repeat))
        if self.penalty_freq is not None:
            fields.append("penalty_freq=" + _float_text(self.penalty_freq))
        if self.penalty_present is not None:
            fields.append("penalty_present=" + _float_text(self.penalty_present))
        return " ".join(fields)


def _float_text(value: float) -> str:
    return repr(float(value))


@dataclass
class _Pending:
    rid: int
    events: "queue.Queue[EngineEvent]" = field(default_factory=queue.Queue)
    terminal: bool = False
    cancel_sent: bool = False
    created: float = field(default_factory=time.monotonic)


class Generation:
    """One admitted engine request.  ``release()`` must be called in a finally."""

    def __init__(self, supervisor: "EngineSupervisor", pending: _Pending, permit: bool, multi: bool):
        self._supervisor = supervisor
        self._pending = pending
        self._permit = permit
        self.multi = multi
        self.rid = pending.rid
        self.terminal = False
        self._released = False

    def next_event(self, timeout: float | None = None) -> EngineEvent | None:
        if self.terminal:
            return None
        try:
            event = self._pending.events.get(timeout=timeout) if timeout is not None else self._pending.events.get()
        except queue.Empty:
            return None
        if event.kind in ("done", "error", "engine_error"):
            self.terminal = True
        return event

    def cancel(self) -> None:
        self._supervisor._cancel(self)

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._supervisor._release(self)


class EngineSupervisor:
    def __init__(self, config, argv: list[str]):
        self.config = config
        self.argv = [str(x) for x in argv]
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._write_lock = threading.Lock()
        self._state = "stopped"
        self._detail = "not started"
        self._proc: subprocess.Popen | None = None
        self._jobs: dict[int, object] = {}
        self._spawn_seq = 0
        self._supervisor_thread: threading.Thread | None = None
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._pending: dict[int, _Pending] = {}
        self._next_rid = 1
        self._multi = False
        self._max_context = int(getattr(config, "max_context", 32768))
        self._shutdown = threading.Event()
        self._ready_event = threading.Event()
        self._permit = threading.BoundedSemaphore(int(getattr(config, "parallel", 1)))
        self._active = 0
        self._waiting = 0
        self._restarts = 0
        self._spawns = 0
        self._last_exit: int | None = None
        self._last_stat: dict | None = None
        self._last_stderr: list[str] = []
        self._info_lines: list[str] = []
        self._ready_monotonic: float | None = None
        self._started_monotonic: float | None = None

    # ---------------------------------------------------------------- lifecycle
    def start(self) -> None:
        with self._lock:
            if self._supervisor_thread is not None and self._supervisor_thread.is_alive():
                return
            self._shutdown.clear()
            self._state = "starting"
            self._detail = "supervisor started"
            self._started_monotonic = time.monotonic()
            self._supervisor_thread = threading.Thread(
                target=self._supervise, name="dsv41-engine-supervisor", daemon=True
            )
            self._supervisor_thread.start()

    def stop(self, timeout: float | None = None) -> None:
        timeout = float(timeout if timeout is not None else getattr(self.config, "stop_timeout", 20.0))
        self._shutdown.set()
        with self._cond:
            proc = self._proc
            ready = self._ready_event.is_set()
            self._cond.notify_all()
        if proc is not None and ready:
            try:
                self._write_line("QUIT")
            except Exception:  # noqa: BLE001 - already gone
                pass
        elif proc is not None:
            # A model load can take minutes; do not wait for READY to stop.
            self._terminate_process(proc, grace=min(2.0, timeout))
        thread = self._supervisor_thread
        if thread is not None:
            thread.join(timeout=timeout)
        with self._lock:
            proc = self._proc
        if proc is not None and proc.poll() is None:
            self._terminate_process(proc, grace=1.0)
        if thread is not None:
            thread.join(timeout=2.0)
        self._fail_all_pending("service is shutting down")
        with self._cond:
            self._state = "stopped"
            self._detail = "stopped by service"
            self._ready_event.clear()
            self._cond.notify_all()

    def _supervise(self) -> None:
        backoff = float(getattr(self.config, "restart_backoff", 1.0))
        max_backoff = float(getattr(self.config, "restart_backoff_max", 30.0))
        startup_timeout = float(getattr(self.config, "startup_timeout", 1800.0))
        restart = bool(getattr(self.config, "restart", True))
        while not self._shutdown.is_set():
            try:
                proc = self._spawn()
            except Exception as exc:  # noqa: BLE001 - logged, retried if configured
                LOGGER.error("engine spawn failed: %s", exc)
                self._set_state("failed", f"spawn failed: {exc}")
                if not restart:
                    return
                if self._sleep_backoff(backoff):
                    break
                backoff = min(max_backoff, max(0.1, backoff * 2.0))
                continue

            deadline = time.monotonic() + startup_timeout
            while not self._shutdown.is_set():
                if self._ready_event.is_set():
                    break
                if proc.poll() is not None:
                    break
                if time.monotonic() >= deadline:
                    break
                self._ready_event.wait(0.25)

            if self._shutdown.is_set():
                self._terminate_process(proc, grace=1.0)
                break
            if not self._ready_event.is_set():
                if proc.poll() is None and time.monotonic() >= deadline:
                    reason = f"READY not seen within {startup_timeout:.0f}s"
                else:
                    reason = f"engine exited during startup (exit code {proc.poll()})"
                LOGGER.error("engine not ready: %s", reason)
                self._terminate_process(proc, grace=1.0)
                self._fail_all_pending(reason)
                self._set_state("failed", reason)
                if not restart:
                    return
                if self._sleep_backoff(backoff):
                    break
                backoff = min(max_backoff, max(0.1, backoff * 2.0))
                continue

            backoff = float(getattr(self.config, "restart_backoff", 1.0))
            rc = proc.wait()
            self._on_engine_exit(proc, rc)
            if self._shutdown.is_set():
                break
            if not restart:
                self._set_state("failed", f"engine exited with code {rc}; restart disabled")
                return
            self._set_state("restarting", f"engine exited with code {rc}; restarting")
            if self._sleep_backoff(backoff):
                break
            backoff = min(max_backoff, max(0.1, backoff * 2.0))
        with self._cond:
            if self._state != "failed":
                self._state = "stopped"
                self._detail = "stopped"
            self._ready_event.clear()
            self._cond.notify_all()

    def _sleep_backoff(self, delay: float) -> bool:
        """Sleep, returning True if shutdown was requested meanwhile."""
        end = time.monotonic() + max(0.0, delay)
        while True:
            remaining = end - time.monotonic()
            if remaining <= 0:
                return self._shutdown.is_set()
            if self._shutdown.wait(timeout=min(0.25, remaining)):
                return True

    def _spawn(self) -> subprocess.Popen:
        with self._lock:
            if self._spawns > 0:
                self._restarts += 1
            self._spawns += 1
            seq = self._spawns
            self._spawn_seq = seq
            self._ready_event.clear()
            self._state = "starting"
            self._detail = f"spawning engine (attempt {seq})"
            self._ready_monotonic = None
            self._info_lines = []
            self._last_stat = None
            self._last_stderr = []
            env = os.environ.copy()
            cuda_bin = getattr(self.config, "cuda_bin", None)
            if cuda_bin:
                env["PATH"] = str(cuda_bin) + os.pathsep + env.get("PATH", "")
            LOGGER.info("starting engine (attempt %d): %s", seq, " ".join(self.argv))
            # Keep the engine out of the service's console process group so a
            # Ctrl+Break/Ctrl+C delivered to the service is handled by the
            # supervisor (which sends QUIT) instead of killing the engine
            # directly.  This is a no-op on non-Windows platforms.
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
            proc = subprocess.Popen(
                self.argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=creationflags,
            )
            self._proc = proc
            job = winjob.create_job()
            if job is not None:
                if winjob.assign_process(job, getattr(proc, "_handle", None)):
                    self._jobs[proc.pid] = job
                else:
                    winjob.close_job(job)
        self._stdout_thread = threading.Thread(
            target=self._stdout_loop, args=(proc, seq), name=f"dsv41-engine-stdout-{seq}", daemon=True
        )
        self._stderr_thread = threading.Thread(
            target=self._stderr_loop, args=(proc, seq), name=f"dsv41-engine-stderr-{seq}", daemon=True
        )
        self._stdout_thread.start()
        self._stderr_thread.start()
        return proc

    def _terminate_process(self, proc: subprocess.Popen, grace: float = 1.0) -> None:
        if proc.poll() is not None:
            self._close_stdin(proc)
            self._close_job(proc)
            return
        try:
            proc.terminate()
        except Exception:  # noqa: BLE001
            pass
        try:
            proc.wait(timeout=max(0.1, grace))
            self._close_stdin(proc)
            self._close_job(proc)
            return
        except Exception:  # noqa: BLE001
            pass
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass
        try:
            proc.wait(timeout=2.0)
        except Exception:  # noqa: BLE001
            pass
        self._close_stdin(proc)
        self._close_job(proc)

    @staticmethod
    def _close_stdin(proc: subprocess.Popen) -> None:
        stream = getattr(proc, "stdin", None)
        if stream is not None:
            try:
                stream.close()
            except Exception:  # noqa: BLE001
                pass

    def _close_job(self, proc: subprocess.Popen) -> None:
        job = self._jobs.pop(proc.pid, None)
        if job is not None:
            winjob.close_job(job)

    def force_restart(self, reason: str) -> None:
        with self._lock:
            proc = self._proc
        if proc is not None and proc.poll() is None:
            LOGGER.warning("forcing engine restart: %s", reason)
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass

    def _on_engine_exit(self, proc: subprocess.Popen, rc: int) -> None:
        self._close_stdin(proc)
        self._close_job(proc)
        with self._cond:
            if self._proc is not proc:
                return
            self._last_exit = rc
            self._proc = None
            self._ready_event.clear()
            self._ready_monotonic = None
            self._cond.notify_all()
        self._fail_all_pending(f"engine exited with code {rc}")

    # ---------------------------------------------------------------- I/O threads
    def _stdout_loop(self, proc: subprocess.Popen, seq: int) -> None:
        assert proc.stdout is not None
        try:
            for raw in proc.stdout:
                line = raw.rstrip("\r\n")
                if not line:
                    continue
                with self._lock:
                    if self._spawn_seq != seq:
                        break
                    current_multi = self._multi
                ready = parse_ready(line)
                if ready is not None:
                    with self._cond:
                        if self._spawn_seq != seq:
                            break
                        self._multi = ready.multi > 1
                        self._max_context = ready.max_context
                        self._ready_monotonic = time.monotonic()
                        self._state = "ready"
                        self._detail = "READY"
                        self._ready_event.set()
                        self._cond.notify_all()
                    LOGGER.info(
                        "engine ready: max_context=%d multi=%s", ready.max_context, self._multi
                    )
                    continue
                event = parse_line(line, current_multi)
                if event is not None:
                    self._dispatch(event)
                    continue
                if line.startswith("STAT"):
                    stat = parse_stat(line)
                    if stat is not None:
                        with self._lock:
                            self._last_stat = stat
                    LOGGER.debug("engine stat: %s", line)
                else:
                    with self._lock:
                        self._info_lines.append(line)
                        if len(self._info_lines) > 200:
                            del self._info_lines[:-200]
                    LOGGER.info("engine: %s", line)
        except Exception as exc:  # noqa: BLE001 - a broken pipe/decoder must not kill the supervisor silently
            LOGGER.warning("engine stdout reader ended: %s", exc)
        finally:
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:  # noqa: BLE001
                pass
            with self._lock:
                same = self._spawn_seq == seq
            if same and not self._shutdown.is_set():
                # Fail waiters promptly; the supervisor thread will notice the
                # exit and apply the restart/backoff policy.
                self._fail_all_pending(f"engine output closed (exit code {proc.poll()})")

    def _stderr_loop(self, proc: subprocess.Popen, seq: int) -> None:
        assert proc.stderr is not None
        verbose = bool(getattr(self.config, "verbose", False))
        try:
            for raw in proc.stderr:
                line = raw.rstrip("\r\n")
                if not line:
                    continue
                with self._lock:
                    self._last_stderr.append(line)
                    if len(self._last_stderr) > 40:
                        del self._last_stderr[:-40]
                LOGGER.log(logging.INFO if verbose else logging.DEBUG, "engine[%d] %s", seq, line)
        except Exception:  # noqa: BLE001
            pass
        finally:
            try:
                if proc.stderr is not None:
                    proc.stderr.close()
            except Exception:  # noqa: BLE001
                pass

    # ---------------------------------------------------------------- protocol routing
    def _target_pending(self, rid: int | None, multi: bool) -> _Pending | None:
        with self._lock:
            if multi:
                return self._pending.get(rid) if rid is not None else None
            if not self._pending:
                return None
            return next(iter(self._pending.values()))

    def _dispatch(self, event: EngineEvent) -> None:
        with self._lock:
            multi = self._multi
            if event.kind in ("token", "done"):
                pending = (
                    self._pending.get(event.rid)
                    if multi
                    else (next(iter(self._pending.values())) if self._pending else None)
                )
                if pending is None:
                    if event.kind == "done":
                        LOGGER.debug("late/unknown DONE (rid=%s)", event.rid)
                    return
                if event.kind == "done":
                    pending.terminal = True
                    self._pending.pop(pending.rid, None)
                pending.events.put(event)
                return
            if event.kind in ("error", "engine_error"):
                if multi and event.rid is None:
                    # A global engine error: fail every in-flight request.
                    LOGGER.error("engine global error: %s", event.message)
                    items = list(self._pending.values())
                    self._pending.clear()
                    for pending in items:
                        pending.terminal = True
                        pending.events.put(
                            EngineEvent(kind="engine_error", rid=pending.rid, message=event.message)
                        )
                    if not items:
                        LOGGER.error("engine error without an active request: %s", event.message)
                    return
                if multi:
                    pending = self._pending.pop(event.rid, None)
                else:
                    if self._pending:
                        pending = self._pending.pop(next(iter(self._pending)), None)
                    else:
                        pending = None
                if pending is not None:
                    pending.terminal = True
                    pending.events.put(event)
                else:
                    LOGGER.error("engine error without an active request: %s", event.message)

    def _fail_all_pending(self, message: str) -> None:
        with self._lock:
            items = list(self._pending.values())
            self._pending.clear()
        if items:
            LOGGER.warning("failing %d in-flight request(s): %s", len(items), message)
        for pending in items:
            if not pending.terminal:
                pending.terminal = True
                pending.events.put(EngineEvent(kind="error", rid=pending.rid, message=message))

    # ---------------------------------------------------------------- submission / cancellation
    def submit(self, prompt_ids: list[int], params: GenerationParams, cancel_check=None,
               image_file: str | None = None) -> Generation:
        if not prompt_ids:
            raise ValueError("prompt token list is empty")
        with self._lock:
            if self._shutdown.is_set():
                raise EngineUnavailable("service is shutting down")
            if self._state != "ready" or not self._ready_event.is_set():
                raise EngineUnavailable(f"engine is not ready ({self._state}: {self._detail})")
            max_queued = int(getattr(self.config, "max_queued", 64))
            if self._waiting >= max_queued:
                raise EngineUnavailable(
                    f"request queue is full ({self._waiting} waiting, max_queued={max_queued})"
                )
            self._waiting += 1
        queue_timeout = float(getattr(self.config, "queue_timeout", 300.0))
        deadline = time.monotonic() + queue_timeout if queue_timeout > 0 else None
        waiting = True
        permit = False
        try:
            while True:
                if self._shutdown.is_set():
                    raise EngineUnavailable("service is shutting down")
                if cancel_check is not None and cancel_check():
                    raise RequestCancelled()
                if deadline is not None and time.monotonic() >= deadline:
                    raise EngineUnavailable(
                        f"timed out waiting {queue_timeout:.1f}s for a concurrency slot"
                    )
                if self._permit.acquire(timeout=0.2):
                    permit = True
                    break
            with self._lock:
                self._waiting -= 1
                waiting = False
                if self._shutdown.is_set():
                    raise EngineUnavailable("service is shutting down")
                if self._state != "ready" or not self._ready_event.is_set():
                    raise EngineUnavailable(f"engine is not ready ({self._state}: {self._detail})")
                rid = self._next_rid
                self._next_rid += 1
                pending = _Pending(rid)
                self._pending[rid] = pending
                self._active += 1
                multi = self._multi
            line = f"{'GENI' if image_file else 'GEN'} {params.command_fields()}"
            if multi:
                line += f" rid={rid}"
            if image_file:
                line += f" {image_file}"
            line += " " + ",".join(str(int(i)) for i in prompt_ids)
            try:
                self._write_line(line)
            except Exception:
                with self._lock:
                    self._pending.pop(rid, None)
                    self._active = max(0, self._active - 1)
                raise
            return Generation(self, pending, permit=True, multi=multi)
        except Exception:
            with self._lock:
                if waiting:
                    self._waiting -= 1
                    waiting = False
            if permit:
                self._permit.release()
            raise

    def _write_line(self, line: str) -> None:
        with self._write_lock:
            with self._lock:
                proc = self._proc
            if proc is None or proc.stdin is None:
                raise EngineUnavailable("engine process is not running")
            try:
                proc.stdin.write(line + "\n")
                proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as exc:
                raise EngineUnavailable(f"engine input is closed: {exc}") from exc

    def _cancel(self, generation: Generation) -> None:
        with self._lock:
            pending = generation._pending
            if pending.terminal or pending.cancel_sent:
                return
            pending.cancel_sent = True
            multi = generation.multi
        command = f"STOP {generation.rid}" if multi else "STOP"
        try:
            self._write_line(command)
            LOGGER.debug("sent %s", command)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("could not send %s: %s", command, exc)

    def _release(self, generation: Generation) -> None:
        with self._lock:
            pending = generation._pending
            self._pending.pop(pending.rid, None)
            self._active = max(0, self._active - 1)
            was_terminal = pending.terminal or generation.terminal
        if not was_terminal:
            LOGGER.warning("releasing permit for rid=%s before terminal event", pending.rid)
        self._permit.release()

    # ---------------------------------------------------------------- observation
    def _set_state(self, state: str, detail: str) -> None:
        with self._cond:
            self._state = state
            self._detail = detail
            self._cond.notify_all()

    def wait_until_ready(self, timeout: float) -> bool:
        deadline = time.monotonic() + max(0.0, timeout)
        with self._cond:
            while self._state not in ("ready", "failed", "stopped"):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=remaining)
            return self._state == "ready"

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def ready(self) -> bool:
        with self._lock:
            return self._state == "ready" and self._ready_event.is_set()

    @property
    def max_context(self) -> int:
        with self._lock:
            return self._max_context

    @property
    def multi(self) -> bool:
        with self._lock:
            return self._multi

    @property
    def active(self) -> int:
        with self._lock:
            return self._active

    @property
    def waiting(self) -> int:
        with self._lock:
            return self._waiting

    @property
    def capacity(self) -> int:
        return int(getattr(self.config, "parallel", 1))

    @property
    def restarts(self) -> int:
        with self._lock:
            return self._restarts

    @property
    def info_lines(self) -> list[str]:
        with self._lock:
            return list(self._info_lines)

    @property
    def last_stat(self) -> dict | None:
        with self._lock:
            return dict(self._last_stat) if self._last_stat else None

    def snapshot(self) -> dict:
        with self._lock:
            proc = self._proc
            ready_at = self._ready_monotonic
            started = self._started_monotonic
            state = self._state
            detail = self._detail
            multi = self._multi
            max_context = self._max_context
            active = self._active
            waiting = self._waiting
            restarts = self._restarts
            last_exit = self._last_exit
            last_stderr = self._last_stderr[-8:]
        now = time.monotonic()
        return {
            "state": state,
            "detail": detail,
            "ready": state == "ready" and ready_at is not None,
            "pid": proc.pid if proc is not None and proc.poll() is None else None,
            "max_context": max_context,
            "multi": multi,
            "active_requests": active,
            "waiting_requests": waiting,
            "capacity": int(getattr(self.config, "parallel", 1)),
            "restarts": restarts,
            "last_exit_code": last_exit,
            "ready_seconds": round(now - ready_at, 3) if ready_at is not None else None,
            "uptime_seconds": round(now - started, 3) if started is not None else None,
            "last_stderr": last_stderr,
        }
