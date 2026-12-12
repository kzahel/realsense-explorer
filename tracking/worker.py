"""Run tracker inference off the capture thread, always on the newest frame."""

from collections.abc import Callable
import logging
import threading
from typing import Any

from .protocol import FramePacket

log = logging.getLogger("realsense-tracking")


class LatestFrameWorker:
    """A single-slot queue drained by one background thread.

    ``submit`` never blocks on inference: a packet that is still waiting when a
    newer one arrives is replaced and counted as dropped. Packets must own
    their arrays, because the worker reads them after ``submit`` returns.
    """

    def __init__(self, process: Callable[[FramePacket], Any], *, name: str = "tracking-worker") -> None:
        self._process = process
        self._name = name
        self._cond = threading.Condition()
        self._packet: FramePacket | None = None
        self._thread: threading.Thread | None = None
        self.submitted = self.processed = self.dropped = 0

    @property
    def alive(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def submit(self, packet: FramePacket) -> None:
        with self._cond:
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, daemon=True, name=self._name)
                self._thread.start()
            if self._packet is not None:
                self.dropped += 1
            self._packet = packet
            self.submitted += 1
            self._cond.notify()

    def stop(self, timeout: float = 2.0) -> None:
        """Discard any pending packet and join the thread; a later submit restarts it."""
        with self._cond:
            thread, self._thread = self._thread, None
            self._packet = None
            self._cond.notify_all()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    def stats(self) -> dict[str, int]:
        return {"submitted": self.submitted, "processed": self.processed, "dropped": self.dropped}

    def _run(self) -> None:
        me = threading.current_thread()
        while True:
            with self._cond:
                # A thread that outlived a timed-out stop() exits instead of competing.
                while self._packet is None and self._thread is me:
                    self._cond.wait()
                if self._thread is not me:
                    return
                packet, self._packet = self._packet, None
            try:
                self._process(packet)
            except Exception:
                log.exception("tracking worker failed on frame %s", packet.frame_id)
            self.processed += 1
