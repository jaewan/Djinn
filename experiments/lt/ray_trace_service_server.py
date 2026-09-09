"""Provision the detached GPU actor separately from every CPU-only client."""

from __future__ import annotations

import argparse
import json

import ray

from ray_tensor_service import TensorService


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--address", default="auto")
    parser.add_argument("--namespace", default="djinn-ray-baseline")
    parser.add_argument("--name", default="lt-svc")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--component-capacity-bytes", type=int,
                        default=40 * 1024**3)
    parser.add_argument("--component-loader-kind", choices=["huggingface", "synthetic_tensor"],
                        default="huggingface",
                        help="synthetic_tensor is acceptance-only, never comparative")
    parser.add_argument("--component-guard-mode", choices=["validation", "trusted_sync"],
                        default="trusted_sync")
    args = parser.parse_args()
    ray.init(address=args.address, namespace=args.namespace)
    actor = TensorService.options(
        name=args.name, lifetime="detached", get_if_exists=True).remote(
            dtype=args.dtype,
            component_capacity_bytes=args.component_capacity_bytes,
            component_loader_kind=args.component_loader_kind,
            component_guard_mode=args.component_guard_mode)
    description = ray.get(actor.describe.remote())
    print(json.dumps({"status": "ready", "name": args.name,
                      "namespace": args.namespace,
                      "description": description}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
