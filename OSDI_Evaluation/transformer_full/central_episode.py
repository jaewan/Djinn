"""Capable persistent centralized control for the head-intervention episode."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import statistics
import time
import traceback

from .acquire import SNAPSHOT, digest, write_json
from .central_protocol import ERROR, REQUEST, RESPONSE, contract_sha256, recv_frame, send_frame
from .managed_episode import load_case
from .workflow import (
    LAYERS, HEADS, composite_masks, exploration_digest, exploration_masks,
    exploration_mask_batches, normalize_selection, patched_forward,
    select_top_three,
)


CONTRACT = {
    "schema": "djinn.central-head-episode/1",
    "checkpoint": str(SNAPSHOT), "dtype": "float32", "attention": "eager",
    "connection_policy": "one request per phase TCP connection",
    "phases": ["capture", "explore", "composite", "close"],
    "exploration_output": [LAYERS * HEADS, 2],
    "composite_output": [1, 50257],
    "selection": "client top-three signed effects with lexicographic ties",
}
MAX_SESSIONS = 64
SESSION_TTL_SECONDS = 600


def _bytes(value):
    return value.detach().contiguous().cpu().numpy().tobytes()


def _tensor(torch, payload, shape):
    count = 1
    for dim in shape:
        count *= dim
    if len(payload) != count * 4:
        raise ValueError("response payload geometry mismatch")
    return torch.frombuffer(bytearray(payload), dtype=torch.float32).reshape(shape)


def _metadata(op, **fields):
    return dict(contract_sha256=contract_sha256(CONTRACT), op=op, **fields)


def _request(address, metadata, timeout=600):
    host, port_text = address.rsplit(":", 1)
    started = time.perf_counter_ns()
    with socket.create_connection((host, int(port_text)), timeout=timeout) as connection:
        connected = time.perf_counter_ns()
        connection.settimeout(timeout)
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sent = send_frame(connection, REQUEST, metadata, b"")
        sent_at = time.perf_counter_ns()
        kind, response, payload, received = recv_frame(connection)
        finished = time.perf_counter_ns()
    if kind == ERROR:
        raise RuntimeError(response.get("error", "central episode refused request"))
    if kind != RESPONSE or response.get("contract_sha256") != contract_sha256(CONTRACT):
        raise ValueError("invalid central episode response")
    return response, payload, {
        "connect_ms": (connected - started) / 1e6,
        "send_ms": (sent_at - connected) / 1e6,
        "wait_receive_ms": (finished - sent_at) / 1e6,
        "round_trip_ms": (finished - started) / 1e6,
        "request_bytes": sent, "response_bytes": received,
    }


def _capture(torch, model, ids):
    donors = []
    with torch.inference_mode(), ExitStack() as hooks:
        for block in model.transformer.h:
            def hook(_module, args):
                donors.append(args[0][:, -1, :].detach().clone())
            hooks.callback(block.attn.c_proj.register_forward_pre_hook(hook).remove)
        output = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                       use_cache=False, return_dict=False)[0][:, -1, :]
    if len(donors) != LAYERS:
        raise ValueError("incomplete central donor capture")
    return output, tuple(donors)


def serve(host, port, output, batch_heads):
    import torch
    import transformers

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=False)
    model, _case, _clean, _corrupt, _answers = load_case(torch, transformers)
    model = model.cuda().eval()
    values = tuple({**dict(model.named_parameters()), **dict(model.named_buffers())}.values())
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    sessions = {}
    stopped = False
    listener = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((host, port))
    listener.listen(128)
    listener.settimeout(0.5)

    def stop(_signum=None, _frame=None):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    status = {"contract_sha256": contract_sha256(CONTRACT), "requests": 0,
              "failures": 0, "sessions": 0, "pid": os.getpid(),
              "exploration_batch_heads": batch_heads}
    print(json.dumps({"status": "ready", "host": host, "port": port, **status}), flush=True)
    try:
        while not stopped:
            now = time.monotonic()
            for key in [key for key, row in sessions.items()
                        if now - row["last_used"] > SESSION_TTL_SECONDS]:
                del sessions[key]
            try:
                connection, _peer = listener.accept()
            except socket.timeout:
                continue
            with connection:
                connection.settimeout(600)
                connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                try:
                    kind, request, payload, _size = recv_frame(connection)
                    if payload or kind != REQUEST or request.get("contract_sha256") != contract_sha256(CONTRACT):
                        raise ValueError("invalid central episode request")
                    op = request.get("op")
                    started = time.perf_counter_ns()
                    response_payload = b""
                    session_id = request.get("session_id")
                    if op == "capture":
                        if (type(session_id) is not str or len(session_id) != 32
                                or any(char not in "0123456789abcdef" for char in session_id)
                                or session_id in sessions or len(sessions) >= MAX_SESSIONS):
                            raise ValueError("invalid, duplicate, or over-capacity session")
                        clean = request.get("clean_ids")
                        corrupt = request.get("corrupt_ids")
                        answers = request.get("answer_ids")
                        if (type(clean) is not list or type(corrupt) is not list
                                or not clean or len(clean) != len(corrupt)
                                or len(clean) > 64 or type(answers) is not list
                                or len(answers) != 2 or any(type(x) is not int for x in clean + corrupt + answers)):
                            raise ValueError("invalid bounded episode input")
                        clean_tensor = torch.tensor([clean], device="cuda", dtype=torch.int64)
                        corrupt_tensor = torch.tensor([corrupt], device="cuda", dtype=torch.int64)
                        answer_tensor = torch.tensor(answers, device="cuda", dtype=torch.int64)
                        _clean_logits, donors = _capture(torch, model, clean_tensor)
                        corrupt_logits, _unused = _capture(torch, model, corrupt_tensor)
                        baseline = torch.index_select(corrupt_logits, 1, answer_tensor)
                        sessions[session_id] = dict(
                            corrupt=corrupt_tensor, answers=answer_tensor, donors=donors,
                            baseline=baseline.detach(), last_used=now, digest=None,
                        )
                        response_payload = _bytes(baseline)
                        response = _metadata(op, shape=[1, 2])
                    elif op in ("explore", "composite", "close"):
                        if type(session_id) is not str or session_id not in sessions:
                            raise ValueError("unknown central episode session")
                        row = sessions[session_id]
                        row["last_used"] = now
                        if op == "explore":
                            if batch_heads == LAYERS * HEADS:
                                ids = row["corrupt"].expand(LAYERS * HEADS, -1).clone()
                                masks = exploration_masks(torch, ids.shape[1]).cuda()
                                with torch.inference_mode():
                                    scores = patched_forward(
                                        torch, model, ids, masks, row["answers"],
                                        row["donors"], values, selected_only=True,
                                    )
                            else:
                                ids = row["corrupt"].expand(batch_heads, -1).clone()
                                batches = exploration_mask_batches(
                                    torch, ids.shape[1], batch_heads,
                                )
                                with torch.inference_mode():
                                    scores = torch.cat([
                                        patched_forward(
                                            torch, model, ids, masks.cuda(),
                                            row["answers"], row["donors"], values,
                                            selected_only=True,
                                        )
                                        for masks in batches
                                    ], dim=0)
                            candidates = [(layer, head) for layer in range(LAYERS)
                                          for head in range(HEADS)]
                            row["digest"] = exploration_digest(
                                row["baseline"][0].cpu(), scores.cpu(), candidates,
                            )
                            response_payload = _bytes(scores)
                            response = _metadata(op, shape=[LAYERS * HEADS, 2],
                                                 exploration_digest=row["digest"])
                        elif op == "composite":
                            selection = normalize_selection(request.get("selection"))
                            if request.get("exploration_digest") != row["digest"] or row["digest"] is None:
                                raise ValueError("selection is not bound to completed exploration")
                            masks = composite_masks(
                                torch, row["corrupt"].shape[1], selection,
                            ).cuda()
                            with torch.inference_mode():
                                result = patched_forward(
                                    torch, model, row["corrupt"], masks,
                                    row["answers"], row["donors"], values,
                                    selected_only=False,
                                )
                            response_payload = _bytes(result)
                            response = _metadata(op, shape=[1, 50257])
                        else:
                            del sessions[session_id]
                            response = _metadata(op, shape=[])
                    else:
                        raise ValueError("unsupported central episode operation")
                    torch.cuda.synchronize()
                    response["service_ms"] = (time.perf_counter_ns() - started) / 1e6
                    send_frame(connection, RESPONSE, response, response_payload)
                    status["requests"] += 1
                    status["sessions"] = len(sessions)
                except (EOFError, ConnectionError):
                    continue
                except BaseException as error:
                    status["failures"] += 1
                    try:
                        send_frame(connection, ERROR, {"error": str(error)}, b"")
                    except BaseException:
                        pass
    finally:
        listener.close()
        sessions.clear()
        status["stopped"] = True
        status["sessions"] = 0
        status["cuda_allocated_bytes"] = torch.cuda.memory_allocated()
        status["cuda_reserved_bytes"] = torch.cuda.memory_reserved()
        status["cuda_peak_allocated_bytes_after_load"] = torch.cuda.max_memory_allocated()
        status["cuda_peak_reserved_bytes_after_load"] = torch.cuda.max_memory_reserved()
        write_json(output / "server.json", status)


def client(address, reference_path, output, iterations, warmup, *,
           barrier_directory=None, participants=1, client_id="0"):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    import transformers

    torch.set_num_threads(1)
    _model, case, clean, corrupt, answers = load_case(torch, transformers)
    del _model
    reference = torch.load(reference_path, map_location="cpu", weights_only=True)
    expected = tuple(tuple(site) for site in json.loads(
        reference_path.with_suffix(".json").read_text())["selection"])
    samples, profiles = [], []
    session_id = secrets.token_hex(16)
    capture_meta, baseline_body, capture_wire = _request(address, _metadata(
        "capture", session_id=session_id, clean_ids=clean[0].tolist(),
        corrupt_ids=corrupt[0].tolist(), answer_ids=answers.tolist(),
    ))
    baseline = _tensor(torch, baseline_body, (1, 2))[0]
    barrier_wait_ms = 0.0
    if barrier_directory is not None:
        barrier_directory.mkdir(parents=True, exist_ok=True)
        (barrier_directory / f"ready-{client_id}").write_text(
            json.dumps({"pid": os.getpid(), "client_id": client_id}) + "\n"
        )
        barrier_started = time.perf_counter_ns()
        deadline = time.monotonic() + 600
        while len(tuple(barrier_directory.glob("ready-*"))) < participants:
            if time.monotonic() >= deadline:
                raise TimeoutError("central episode cohort barrier")
            time.sleep(0.02)
        barrier_wait_ms = (time.perf_counter_ns() - barrier_started) / 1e6
    for index in range(warmup + iterations):
        episode_started = time.perf_counter_ns()
        explore_meta, scores_body, explore_wire = _request(
            address, _metadata("explore", session_id=session_id),
        )
        scores = _tensor(torch, scores_body, (LAYERS * HEADS, 2))
        decision_started = time.perf_counter_ns()
        selection, _effects = select_top_three(baseline, scores)
        decision_ms = (time.perf_counter_ns() - decision_started) / 1e6
        if selection != expected:
            raise AssertionError("central selection differs from oracle")
        composite_meta, composite_body, composite_wire = _request(address, _metadata(
            "composite", session_id=session_id,
            selection=[list(site) for site in selection],
            exploration_digest=explore_meta["exploration_digest"],
        ))
        composite = _tensor(torch, composite_body, (1, 50257))[0]
        if not torch.allclose(scores, reference["scores"], rtol=1e-4, atol=1e-5):
            raise AssertionError("central exploration differs from oracle")
        if not torch.allclose(composite, reference["composite"], rtol=1e-4, atol=1e-5):
            raise AssertionError("central composite differs from oracle")
        complete_ms = (time.perf_counter_ns() - episode_started) / 1e6
        row = {
            "complete_episode_ms": complete_ms, "client_decision_ms": decision_ms,
            "explore_round_trip_ms": explore_wire["round_trip_ms"],
            "composite_round_trip_ms": composite_wire["round_trip_ms"],
            "explore_service_ms": explore_meta["service_ms"],
            "composite_service_ms": composite_meta["service_ms"],
            "selection": [list(site) for site in selection],
        }
        if index >= warmup:
            samples.append(complete_ms)
            profiles.append(row)
    close_meta, close_body, close_wire = _request(
        address, _metadata("close", session_id=session_id),
    )
    if close_body or close_meta.get("shape") != []:
        raise ValueError("invalid close acknowledgement")
    write_json(output, {
        "arm": "central_episode", "count": len(samples),
        "median_ms": statistics.median(samples), "max_ms": max(samples),
        "profiles": profiles, "selection": [list(site) for site in expected],
        "cuda_initialized": torch.cuda.is_initialized(),
        "contract_sha256": contract_sha256(CONTRACT),
        "capture_setup_ms": capture_wire["round_trip_ms"],
        "capture_service_ms": capture_meta["service_ms"],
        "close_ms": close_wire["round_trip_ms"],
        "lifecycle_scope": "one retained capture; repeated explore-decision-composite turns; one close",
        "client_id": client_id, "participants": participants,
        "barrier_wait_ms": barrier_wait_ms,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    command = sub.add_parser("serve")
    command.add_argument("--host", default="127.0.0.1")
    command.add_argument("--port", required=True, type=int)
    command.add_argument("--output", required=True, type=Path)
    command.add_argument("--exploration-batch-heads", type=int, default=LAYERS * HEADS)
    command = sub.add_parser("client")
    command.add_argument("--address", required=True)
    command.add_argument("--reference", required=True, type=Path)
    command.add_argument("--output", required=True, type=Path)
    command.add_argument("--iterations", type=int, default=4)
    command.add_argument("--warmup", type=int, default=1)
    command.add_argument("--barrier-directory", type=Path)
    command.add_argument("--participants", type=int, default=1)
    command.add_argument("--client-id", default="0")
    args = parser.parse_args()
    try:
        if args.mode == "serve":
            if args.exploration_batch_heads != LAYERS * HEADS and (
                    args.exploration_batch_heads <= 0
                    or HEADS % args.exploration_batch_heads):
                parser.error("exploration batch must be 144 or evenly divide 12")
            serve(args.host, args.port, args.output, args.exploration_batch_heads)
        else:
            client(args.address, args.reference, args.output,
                   args.iterations, args.warmup,
                   barrier_directory=args.barrier_directory,
                   participants=args.participants, client_id=args.client_id)
    except BaseException:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
