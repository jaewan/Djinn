"""Serial dispatch for explicitly submitted, ordered SAM workflows."""
from concurrent.futures import Future
from dataclasses import dataclass, field
from queue import SimpleQueue
from threading import Condition, Thread
from time import monotonic
from uuid import uuid4


DEADLINE_SECONDS = 1.5


def error(code, message):
    return {"status": "error", "code": code, "message": message}


class Activation(Future):
    """Trusted rollout request and the opaque ticket required by dependent opens."""

    def __init__(self):
        super().__init__()
        self._ticket = uuid4().hex
        self.set_running_or_notify_cancel()

    @property
    def ticket(self):
        return self._ticket


@dataclass(frozen=True)
class Reload:
    factory: object
    prepared: str | None
    activation: Activation
    release: float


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
        self.published_activations = {}
        self.failed_activation = None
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
        for step in steps:
            if "_required_generation" in step:
                raise ValueError("generation scope is set by the service")
            if "activation_ticket" in step:
                ticket = step["activation_ticket"]
                if step["op"] != "open" or type(ticket) is not str or len(ticket) != 32:
                    raise ValueError("expected a trusted activation ticket on the open request")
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
            activation = Activation()
            self.reload = Reload(factory, prepared, activation, monotonic())
            self.cv.notify_all()
            return activation

    def _eligible(self, flow, pinned):
        if self.reload is None or flow.op != "open" or flow.sid in pinned:
            return True
        ticket = flow.steps[flow.index].get("activation_ticket")
        # Unknown tickets can fail immediately. Unbound opens and known
        # activations must pass the in-flight reload barrier before opening.
        return ticket is not None and ticket != self.reload.activation.ticket and ticket not in self.published_activations

    def _take(self):
        if self.busy:
            return None
        now = monotonic()
        pinned = set()
        if self.reload:
            pinned = set(self.worker.generation_status()["session_generations"])
            may_collect = not self.unwritten_tracks or now - self.reload.release >= DEADLINE_SECONDS
            if may_collect and (self.allow_overlap or not pinned):
                # A cold load serves new arrivals. Finish an older ready
                # workflow first when it already owns a generation lease.
                earlier = [f for f in self.pending if f.sid in pinned and f.release < self.reload.release
                           and self._eligible(f, pinned)]
                if self.deadline_order and earlier and self.reload.prepared is None:
                    first = min(earlier, key=lambda f: f.release)
                    if first.op != "close":
                        return first
                return self.reload
        heads = {}
        for flow in self.pending:
            heads.setdefault(flow.sid, flow)
        ready = [f for f in heads.values() if self._eligible(f, pinned)]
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

    def _execute_step(self, request):
        ticket = request.get("activation_ticket")
        if ticket is None:
            return self.execute(request)
        if self.failed_activation is not None and ticket == self.failed_activation[0]:
            return error("reload_failed", self.failed_activation[1])
        scope = self.published_activations.get(ticket)
        if scope is None:
            return error("activation_unavailable", "activation ticket is unknown or retired")
        return self.execute(dict(request, _required_generation=scope))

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
                    reply = self._execute_step(task.steps[task.index])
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
                future = task.activation
                try:
                    scope = (self.worker.generations.finish_preparation(task.prepared, publish=True)
                             if task.prepared is not None else self.worker.reload_predictor(task.factory))
                except Exception as exc:
                    with self.cv:
                        self.failed_activation = (future.ticket, str(exc))
                        pins = self.worker.generation_status()["session_generations"]
                        for f in self.pending[:]:
                            if f.op == "open" and f.sid not in pins and "activation_ticket" not in f.steps[f.index]:
                                f.replies.put((error("reload_failed", str(exc)), True))
                                self.pending.remove(f)
                        self.reload = None
                        self.busy = False
                        self.cv.notify_all()
                    future.set_exception(exc)
                else:
                    with self.cv:
                        live = {scope, *self.worker.generation_status()["session_generations"].values()}
                        self.published_activations = {ticket: candidate for ticket, candidate
                                                      in self.published_activations.items() if candidate in live}
                        self.published_activations[future.ticket] = scope
                        self.reload = None
                        self.busy = False
                        self.cv.notify_all()
                    future.set_result(scope)
                del future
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
            pending.activation.set_exception(RuntimeError("workflow service stopped"))
        self.thread.join()
