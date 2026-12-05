"""Serial dispatch for explicitly submitted, ordered SAM workflows."""
from concurrent.futures import Future
from dataclasses import dataclass, field
from queue import SimpleQueue
from threading import Condition, Thread
from time import monotonic


DEADLINE_SECONDS = 1.5


def error(code, message):
    return {"status": "error", "code": code, "message": message}


@dataclass(eq=False)
class Workflow:
    sid: str
    steps: tuple
    release: float
    ready: float
    stream_open: bool = False
    index: int = 0
    replies: SimpleQueue = field(default_factory=SimpleQueue)

    @property
    def op(self):
        return self.steps[self.index]["op"]


class WorkflowService:
    """A ready queue with equal relative deadlines, a model reload barrier and streamed replies."""

    def __init__(self, worker, *, allow_overlap, deadline_order=True, execute=None):
        self.worker = worker
        self.execute = worker.handle if execute is None else execute
        self.allow_overlap = allow_overlap
        self.deadline_order = deadline_order
        self.defer_cleanup_until_written = True
        self.cv = Condition()
        self.pending = []
        self.unwritten_tracks = {}
        self.reload = None
        self.busy = False
        self.stopping = False
        self.thread = Thread(target=self._run, name="sam-workflows", daemon=True)
        self.thread.start()

    def submit(self, steps, *, streaming=False):
        if not isinstance(steps, (list, tuple)) or not 1 <= len(steps) <= 8:
            raise ValueError("expected one to eight ordered requests")
        if not all(isinstance(s, dict) and isinstance(s.get("session_id"), str)
                   and s.get("op") in ("open", "edit", "track", "observe", "close") for s in steps):
            raise ValueError("invalid workflow step")
        sid = steps[0]["session_id"]
        if any(s["session_id"] != sid for s in steps):
            raise ValueError("each workflow belongs to one session")
        with self.cv:
            if self.stopping or len(self.pending) >= 64:
                raise RuntimeError("workflow queue unavailable")
            now = monotonic()
            flow = Workflow(sid, tuple(steps), now, now, stream_open=streaming)
            self.pending.append(flow)
            self.cv.notify_all()
        return flow

    def written(self, flow, index):
        with self.cv:
            if self.unwritten_tracks.pop((flow, index), None) is not None:
                self.cv.notify_all()

    def detach(self, flow):
        with self.cv:
            flow.stream_open = False
            for key in [k for k in self.unwritten_tracks if k[0] is flow]:
                del self.unwritten_tracks[key]
            self.cv.notify_all()

    def prepare(self, factory):
        """Trusted admin call. Only prewarm a spare generation during a genuine idle window."""
        with self.cv:
            if (self.stopping or self.busy or self.pending or self.unwritten_tracks
                    or self.reload or not self.allow_overlap):
                return None
            self.busy = True
        try:
            return self.worker.generations.prepare(factory)
        finally:
            with self.cv:
                self.busy = False
                self.cv.notify_all()

    def request_reload(self, *, factory=None, prepared=None):
        """Authorize publication; subsequent new opens wait for this barrier."""
        if (factory is None) == (prepared is None):
            raise ValueError("provide exactly one replacement factory or prepared scope")
        with self.cv:
            if self.stopping or self.reload is not None:
                raise RuntimeError("reload unavailable")
            future = Future()
            future.set_running_or_notify_cancel()
            self.reload = (factory, prepared, future, monotonic())
            self.cv.notify_all()
            return future

    def _take(self):
        if self.busy:
            return None
        now = monotonic()
        pinned = set()
        if self.reload:
            pinned = set(self.worker.generation_status()["session_generations"])
            may_collect = not self.unwritten_tracks or now - self.reload[3] >= DEADLINE_SECONDS
            if may_collect and (self.allow_overlap or not pinned):
                # A cold load serves new arrivals. Finish an older ready
                # workflow first when it already owns a generation lease.
                earlier = [f for f in self.pending if f.sid in pinned and f.release < self.reload[3]]
                if self.deadline_order and earlier and self.reload[1] is None:
                    first = min(earlier, key=lambda f: f.release)
                    if first.op != "close":
                        return first
                return self.reload
        heads = {}
        for flow in self.pending:
            heads.setdefault(flow.sid, flow)
        ready = [f for f in heads.values() if not (self.reload and f.op == "open" and f.sid not in pinned)]
        if self.deadline_order and self.unwritten_tracks:
            # Retirement collects Python cycles and can stall the socket writer
            # after the GPU has finished. Useful requests remain dispatchable.
            ready = [f for f in ready if f.op != "close" or now-f.ready >= DEADLINE_SECONDS]
        if not ready:
            return None
        if self.deadline_order:
            # A close may yield to useful work for one study deadline. It must
            # eventually release its lease even under a stream of new sessions.
            return min(ready, key=lambda f: (f.op == "close" and now-f.ready < DEADLINE_SECONDS, f.release))
        return min(ready, key=lambda f: f.ready)

    def _run(self):
        while True:
            with self.cv:
                while True:
                    if self.stopping:
                        return
                    now = monotonic()
                    for key in [k for k, expiry in self.unwritten_tracks.items() if expiry <= now]:
                        del self.unwritten_tracks[key]
                    task = self._take()
                    if task is not None:
                        break
                    expiry = min(self.unwritten_tracks.values(), default=None)
                    self.cv.wait(None if expiry is None else max(0, expiry-now))
                self.busy = True
            if isinstance(task, Workflow):
                try:
                    reply = self.execute(task.steps[task.index])
                except Exception as exc:
                    reply = error("outcome_unknown", str(exc))
                with self.cv:
                    if (self.defer_cleanup_until_written and self.deadline_order and task.stream_open
                            and task.op == "track" and reply["status"] == "ok"):
                        self.unwritten_tracks[task, task.index] = monotonic() + DEADLINE_SECONDS
                    task.index += 1
                    last = task.index == len(task.steps) or reply["status"] != "ok"
                    if last:
                        self.pending.remove(task)
                    else:
                        task.ready = monotonic()
                    task.replies.put((reply, last))
                    self.busy = False
                    self.cv.notify_all()
                del reply
            else:
                factory, prepared, future, _ = task
                try:
                    scope = (self.worker.generations.finish_preparation(prepared, publish=True)
                             if prepared is not None else self.worker.reload_predictor(factory))
                except Exception as exc:
                    with self.cv:
                        pins = self.worker.generation_status()["session_generations"]
                        for f in self.pending[:]:
                            if f.op == "open" and f.sid not in pins:
                                f.replies.put((error("reload_failed", str(exc)), True))
                                self.pending.remove(f)
                        self.reload = None
                        self.busy = False
                        self.cv.notify_all()
                    future.set_exception(exc)
                else:
                    with self.cv:
                        self.reload = None
                        self.busy = False
                        self.cv.notify_all()
                    future.set_result(scope)
                del factory, future
            del task

    def close(self):
        with self.cv:
            self.stopping = True
            self.cv.notify_all()
            self.cv.wait_for(lambda: not self.busy)
            for f in self.pending:
                f.replies.put((error("worker_stopped", "workflow service stopped"), True))
            self.pending.clear()
            self.unwritten_tracks.clear()
            pending, self.reload = self.reload, None
        if pending:
            pending[2].set_exception(RuntimeError("workflow service stopped"))
        self.thread.join()
