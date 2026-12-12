"""Run tracker inference off the capture thread, always on the newest frame."""

from collections.abc import Callable
import logging
import threading
from typing import Any

from .protocol import FramePacket

log = logging.getLogger("realsense-tracking")


class _Run:
    """One worker thread's lifetime; ``cancelled`` fences everything it would publish."""

    __slots__ = ("thread", "cancelled")

    def __init__(self, target: Callable[["_Run"], None], name: str) -> None:
        self.cancelled = threading.Event()
        self.thread = threading.Thread(target=target, args=(self,), daemon=True, name=name)


class LatestFrameWorker:
    """A single-slot queue drained by one background thread.

    ``submit`` never blocks on inference: a packet that is still waiting when a
    newer one arrives is replaced and counted as dropped. Packets must own
    their arrays, because the worker reads them after ``submit`` returns.

    Each packet goes through ``process`` and, if given, its return value through
    ``publish``. Every run (``start`` to ``stop``) has its own cancellation event:
    ``stop`` sets it under the publish lock, so once ``stop`` returns, a thread from
    that run never publishes again, even if it outlived the join timeout inside a
    slow ``process`` call. Put side effects that must not leak across runs (such as
    camera sessions) in ``publish``, not ``process``.
    """

    def __init__(
        self, process: Callable[[FramePacket], Any], publish: Callable[[Any], Any] | None = None,
        *, name: str = "tracking-worker",
    ) -> None:
        self._process = process
        self._publish = publish
        self._name = name
        self._cond = threading.Condition()
        self._publish_lock = threading.Lock()
        self._packet: FramePacket | None = None
        self._run: _Run | None = None
        self.submitted = self.processed = self.dropped = self.fenced = 0

    @property
    def alive(self) -> bool:
        run = self._run
        return run is not None and run.thread.is_alive()

    def start(self) -> None:
        """Begin a run with fresh cancellation state; no-op if one is already running."""
        with self._cond:
            self._start_locked()

    def _start_locked(self) -> None:
        if self._run is None:
            self._run = _Run(self._loop, self._name)
            self._run.thread.start()

    def submit(self, packet: FramePacket) -> None:
        with self._cond:
            self._start_locked()
            if self._packet is not None:
                self.dropped += 1
            self._packet = packet
            self.submitted += 1
            self._cond.notify_all()

    def stop(self, timeout: float = 2.0) -> None:
        """Cancel the run, discard any pending packet and join; a later start/submit begins a new run."""
        with self._cond:
            run, self._run = self._run, None
            self._packet = None
            self._cond.notify_all()
        if run is None:
            return
        # Waits at most for an in-progress publish, never for inference.
        with self._publish_lock:
            run.cancelled.set()
        if run.thread is not threading.current_thread():
            run.thread.join(timeout)

    def stats(self) -> dict[str, int]:
        return {"submitted": self.submitted, "processed": self.processed, "dropped": self.dropped,
                "fenced": self.fenced}

    def _loop(self, run: _Run) -> None:
        while True:
            with self._cond:
                # A thread that outlived a timed-out stop() exits instead of competing.
                while self._packet is None and self._run is run:
                    self._cond.wait()
                if self._run is not run:
                    return
                packet, self._packet = self._packet, None
            try:
                output = self._process(packet)
                with self._publish_lock:
                    if run.cancelled.is_set():
                        self.fenced += 1
                        return
                    if self._publish is not None:
                        self._publish(output)
            except Exception:
                log.exception("tracking worker failed on frame %s", packet.frame_id)
            self.processed += 1
