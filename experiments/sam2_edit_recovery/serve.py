"""Run one comparison arm in a fresh worker process on localhost.

The tiny JSON-over-TCP adapter is identical for both arms. It is a test
transport, not a claim about Djinn's deployed wire protocol.
"""
from __future__ import annotations

import argparse
from functools import wraps
import json
import os
from pathlib import Path
import socketserver
import sys
import traceback
import uuid

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORKSPACE = REPO.parent
ASSETS = WORKSPACE / "Djinn_v4_integrated_data_plane/artifacts/asplos/sam2_assets"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from harness_support import Hooks  # noqa: E402


def synchronize_offloaded_outputs(predictor, device):
    """Join SAM's nonblocking D2H before its caller reads the CPU state."""
    import torch

    def fence(method):
        @wraps(method)
        def synchronized(*args, **kwargs):
            result = method(*args, **kwargs)
            torch.cuda.current_stream(device).synchronize()
            return result
        return synchronized

    predictor._run_single_frame_inference = fence(predictor._run_single_frame_inference)
    predictor._run_memory_encoder = fence(predictor._run_memory_encoder)


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def execute_request(self, request):
        gpu_measure = (self.device.startswith("cuda") and
                       (self.benchmark or (request.get("session_id") == "lost-bob" and
                        request.get("op") in {"open", "edit", "track"})))
        if gpu_measure:
            import torch
            torch.cuda.synchronize(self.device)
            # Retiring the prior RPC thread may free tensors between these
            # calls. Read the starting value inside the peak window.
            torch.cuda.reset_peak_memory_stats(self.device)
            start_stats = torch.cuda.memory_stats(self.device)
            before = start_stats["allocated_bytes.all.current"]
        try:
            return self.worker.handle(request)
        finally:
            if gpu_measure:
                torch.cuda.synchronize(self.device)
                stats = torch.cuda.memory_stats(self.device)
                self.hooks.event("benchmark_gpu_allocation" if self.benchmark else "bob_gpu_allocation", {
                    "offer_id": request.get("offer_id"), "device": self.device,
                    "session_id": request.get("session_id"), "attempt": request.get("attempt"),
                    "op": request.get("op"), "allocated_before_bytes": before,
                    "allocator_ooms": stats["num_ooms"] - start_stats["num_ooms"],
                    "allocated_after_bytes": stats["allocated_bytes.all.current"],
                    "peak_allocated_bytes": stats["allocated_bytes.all.peak"],
                    "peak_reserved_bytes": stats["reserved_bytes.all.peak"]})

    def enable_workflows(self, cap_mib, *, deadline_order=True, resident=True):
        import torch
        from workflow_service import WorkflowService
        expandable = False
        if self.device.startswith("cuda"):
            device = torch.device(self.device).index
            if device is None:
                device = torch.cuda.current_device()
            expandable = any(s["is_expandable"] and s["device"] == device for s in torch.cuda.memory_snapshot())
        single_slot = getattr(getattr(self.worker, "generations", None), "single_slot", False)
        overlap_minimum = 860 if single_slot else 1000
        self.workflows = WorkflowService(self.worker, allow_overlap=bool(
            resident and expandable and cap_mib is not None and cap_mib >= overlap_minimum),
            deadline_order=deadline_order, execute=self.execute_request)
        return self.workflows

    def server_close(self):
        if getattr(self, "workflows", None) is not None:
            self.workflows.close()
        super().server_close()


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            line = self.rfile.readline(8 * 1024 * 1024)
            if not line or not line.endswith(b"\n"):
                raise ValueError("request exceeds frame limit or is incomplete")
            request = json.loads(line)
            hooks = self.server.hooks
            scheduler = getattr(self.server, "workflows", None)
            if request.get("op") != "__hook__":
                offers = request.get("steps") if scheduler and request.get("op") == "workflow" else [request]
                if isinstance(offers, list) and len(offers) <= 8:
                    for offer in offers:
                        if isinstance(offer, dict):
                            hooks.event("rpc_received", {k: offer.get(k) for k in
                                        ("session_id", "attempt", "op", "offer_id")})
            if "_required_generation" in request or ("activation_ticket" in request and scheduler is None):
                response = {"status": "error", "code": "activation_unavailable",
                            "message": "generation selection requires a workflow ticket"}
            elif scheduler is not None and request.get("op") not in ("__hook__", "revoke"):
                batch = request.get("op") == "workflow"
                try:
                    flow = scheduler.submit(request.get("steps") if batch else [request], streaming=True)
                except (ValueError, RuntimeError) as exc:
                    response = {"status": "error", "code": "workflow_refused", "message": str(exc)}
                else:
                    try:
                        for index, step in enumerate(flow.steps):
                            response, last = flow.replies.get()
                            if step.get("drop_reply") and response.get("status") == "ok":
                                hooks.event("transport_drop_after_commit", {
                                    "offer_id": step.get("offer_id"), "session_id": flow.sid,
                                    "attempt": step.get("attempt"), "op": step["op"],
                                    "revision": response.get("revision")})
                                return
                            self.wfile.write(json.dumps(response, separators=(",", ":"), allow_nan=False).encode() + b"\n")
                            if step["op"] == "track":
                                scheduler.written(flow, index)
                            if last:
                                return
                    finally:
                        scheduler.detach(flow)
            elif request.get("op") == "__hook__":
                action = request["action"]
                key = (request["session_id"], request["attempt"], request["stage"])
                if action == "arm":
                    hooks.arm(*key, request["fault_action"])
                    response = {"status": "ok"}
                elif action == "wait":
                    response = {"status": "ok", "reached": hooks.wait_reached(*key, request.get("timeout", 30))}
                elif action == "release":
                    hooks.release(*key)
                    response = {"status": "ok"}
                else:
                    raise ValueError("unknown hook action")
            else:
                response = self.server.execute_request(request)
            if request.get("op") != "__hook__" and request.get("drop_reply") and response.get("status") == "ok":
                hooks.event("transport_drop_after_commit", {
                    "offer_id": request["offer_id"],
                    "session_id": request.get("session_id"), "attempt": request.get("attempt"),
                    "op": request.get("op"), "revision": response.get("revision")})
                return
            self.wfile.write(json.dumps(response, separators=(",", ":"), allow_nan=False).encode() + b"\n")
        except Exception as exc:
            self.server.hooks.event("harness_exception", {"error": repr(exc), "traceback": traceback.format_exc()})
            try:
                self.wfile.write(json.dumps({"status": "error", "code": "harness_error", "message": str(exc)}).encode() + b"\n")
            except OSError:
                pass


def build_predictor_generation(args, hooks):
    from sam2.build_sam import build_sam2_video_predictor

    predictor = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_t.yaml",
        str(getattr(args, "checkpoint", None) or args.assets / "checkpoints/sam2.1_hiera_tiny.pt"), device=args.device)
    if args.device.startswith("cuda") and args.offload_state_to_cpu:
        synchronize_offloaded_outputs(predictor, args.device)
    positions = None
    if args.model_positions:
        from model_positions import ModelPositions
        positions = ModelPositions(predictor.image_encoder.neck.position_encoding)
        positions.omit_cached_positions = args.omit_model_positions
    if not args.benchmark:
        hooks.instrument(predictor)
    return predictor, positions


def build_worker(args, hooks, incarnation):
    predictor, positions = build_predictor_generation(args, hooks)
    if args.arm == "native":
        from native_worker import NativeWorker as Worker
    elif args.arm == "direct":
        from benchmark import DirectWorker as Worker
    else:
        from djinn_worker import DjinnWorker as Worker
    options = {"positions": positions} if args.arm in ("native", "djinn") and not args.inline_model_positions else {}
    if getattr(args, "host_continuations", False):
        if args.arm != "djinn":
            raise ValueError("host continuations require the Djinn worker")
        options["host_continuations"] = True
    return Worker(predictor, {u: str(args.inputs / u) for u in ("alice", "bob")},
                    incarnation=incarnation, reply_budget=32 * 1024 * 1024,
                    hooks=hooks, device=args.device,
                    offload_video_to_cpu=args.offload_video_to_cpu,
                    offload_state_to_cpu=args.offload_state_to_cpu, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=["native", "djinn", "direct"])
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--ready", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--assets", default=ASSETS, type=Path)
    parser.add_argument("--offload-video-to-cpu", action="store_true")
    parser.add_argument("--offload-state-to-cpu", action="store_true")
    parser.add_argument("--model-positions", action="store_true")
    parser.add_argument("--single-predictor-slot", action="store_true",
                        help="materialize exact SAM weight generations in one CUDA predictor")
    parser.add_argument("--scheduled-workflows", action="store_true",
                        help="enable the Djinn SAM workflow queue and stream ordered steps over one RPC")
    parser.add_argument("--host-continuations", action="store_true",
                        help="store Djinn's committed manifest and payload in CPU memory")
    parser.add_argument("--inline-model-positions", action="store_true",
                        help="share position grids during inference but serialize them in Djinn continuations")
    parser.add_argument("--omit-model-positions", action="store_true",
                        help="omit qualified image-cache position lists from Djinn snapshots")
    parser.add_argument("--allocator-mib", type=int)
    parser.add_argument("--benchmark", action="store_true", help="disable correctness tracing and measure serial GPU offers")
    args = parser.parse_args()
    if args.single_predictor_slot and (
            not args.scheduled_workflows or args.allocator_mib is None or args.allocator_mib < 860
            or args.offload_video_to_cpu or args.offload_state_to_cpu):
        parser.error("--single-predictor-slot requires scheduled resident workflows and a CUDA cap of at least 860 MiB")
    if args.scheduled_workflows:
        if args.arm != "djinn" or args.inline_model_positions:
            parser.error("--scheduled-workflows requires the Djinn worker with qualified model positions")
        args.host_continuations = args.omit_model_positions = True
    if args.host_continuations and args.arm != "djinn":
        parser.error("--host-continuations requires --arm djinn")
    if args.omit_model_positions:
        if args.arm != "djinn" or args.inline_model_positions:
            parser.error("omission requires the Djinn worker and excludes the inline control")
        args.model_positions = True
    if args.inline_model_positions and (not args.model_positions or args.arm != "djinn"):
        parser.error("inline control requires --arm djinn --model-positions")
    if args.allocator_mib is not None and (args.allocator_mib <= 0 or not args.device.startswith("cuda")):
        parser.error("allocator cap requires a positive MiB value and a CUDA device")
    if args.arm == "direct" and not args.benchmark:
        parser.error("direct SAM is a benchmark baseline only")
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("DJINN_IMPORT_MODE", "managed")
    os.environ.setdefault("TQDM_DISABLE", "1")
    sys.path.insert(0, str(args.assets / "sam2"))
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    if args.device.startswith("cuda"):
        if args.allocator_mib is not None:
            total = torch.cuda.get_device_properties(args.device).total_memory
            torch.cuda.set_per_process_memory_fraction(args.allocator_mib * 2**20 / total, args.device)
        torch.cuda.manual_seed_all(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    hooks = Hooks(args.events, enabled=not args.benchmark)
    incarnation = str(uuid.uuid4())
    worker = build_worker(args, hooks, incarnation)
    if args.single_predictor_slot:
        checkpoint = args.assets / "checkpoints/sam2.1_hiera_tiny.pt"
        worker.generations.enable_single_slot(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    with Server(("127.0.0.1", 0), Handler) as server:
        server.hooks, server.worker, server.device = hooks, worker, args.device
        server.benchmark = args.benchmark
        if args.scheduled_workflows:
            scheduling = server.enable_workflows(args.allocator_mib,
                                      resident=not (args.offload_video_to_cpu or args.offload_state_to_cpu))
            if args.single_predictor_slot and not scheduling.allow_overlap:
                parser.error("--single-predictor-slot requires expandable CUDA allocator segments")
        startup_gpu = None
        if args.benchmark and args.device.startswith("cuda"):
            torch.cuda.synchronize(args.device)
            stats = torch.cuda.memory_stats(args.device)
            startup_gpu = {key: stats[key] for key in ("allocated_bytes.all.peak", "reserved_bytes.all.peak",
                                                       "allocated_bytes.all.current", "reserved_bytes.all.current")}
        ready_tmp = args.ready.with_suffix(".tmp")
        ready_tmp.write_text(json.dumps({"port": server.server_address[1], "arm": args.arm,
                                          "benchmark": args.benchmark, "model_positions": args.model_positions,
                                          "inline_model_positions": args.inline_model_positions,
                                          "omit_model_positions": args.omit_model_positions, "startup_gpu": startup_gpu,
                                          "host_continuations": args.host_continuations, "scheduled_workflows": args.scheduled_workflows,
                                          "single_predictor_slot": args.single_predictor_slot,
                                          "allocator_mib": args.allocator_mib,
                                          "worker_incarnation": incarnation,
                                          "pid": os.getpid(), "device": args.device,
                                          "placement": {"offload_video_to_cpu": args.offload_video_to_cpu,
                                                        "offload_state_to_cpu": args.offload_state_to_cpu}}) + "\n")
        ready_tmp.replace(args.ready)
        server.serve_forever(poll_interval=0.2)


if __name__ == "__main__":
    main()
