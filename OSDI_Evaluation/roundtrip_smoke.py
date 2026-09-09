"""Exp C foundation: a real client -> server round-trip over TCP loopback.

Validates the end-to-end architecture the paper describes (SRG/RPC/execution),
which the original §9.1 harness bypassed. Run AFTER starting a server:
    python3 -m djinn.server --port 5556 --gpu 0
"""
import argparse
import asyncio
import time


async def run(model_id: str, server: str, iters: int):
    import torch
    from djinn.config import DjinnConfig
    from djinn.backend.runtime.initialization import init_async
    from djinn.core.coordinator import get_coordinator
    from djinn.core.enhanced_model_manager import EnhancedModelManager
    from djinn.core.ghost_loader import create_hf_ghost_model

    cfg = DjinnConfig()
    cfg.network.remote_server_address = server
    host, port = server.split(":")
    cfg.network.control_port = int(port)
    cfg.network.data_port = int(port)

    print(f"[client] connecting to {server} ...", flush=True)
    await init_async(cfg)
    coord = get_coordinator()
    assert coord is not None, "no coordinator"
    print("[client] connected", flush=True)

    mgr = EnhancedModelManager(coordinator=coord)
    print(f"[client] ghost-loading {model_id}", flush=True)
    model = create_hf_ghost_model(model_id, task='causal-lm')
    print("[client] registering model", flush=True)
    fp = await mgr.register_model(model, model_id=model_id)
    print(f"[client] registered fingerprint={str(fp)[:16]}", flush=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.pad_token = tok.eos_token
    inp = tok("Hello", return_tensors='pt')
    input_dict = {"input_ids": inp['input_ids']}

    print(f"[client] executing {iters} round-trips", flush=True)
    lat = []
    for i in range(iters):
        t0 = time.perf_counter()
        out = await mgr.execute_model(model, input_dict)
        lat.append((time.perf_counter() - t0) * 1000)
        shape = getattr(out, 'shape', None)
        print(f"[client] iter {i}: {lat[-1]:.1f} ms, out_shape={shape}", flush=True)

    import statistics
    print(f"[client] OK — median {statistics.median(lat):.1f} ms over {iters} round-trips", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--server", default="127.0.0.1:5556")
    ap.add_argument("--iters", type=int, default=5)
    a = ap.parse_args()
    asyncio.run(run(a.model, a.server, a.iters))
