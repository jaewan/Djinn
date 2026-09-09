#!/usr/bin/env python3
"""Source-driven placement ledger; no model weights or CUDA contexts.

Run FlexGen's actual layer weight-spec constructors and placement-choice helper,
replacing only allocation with a recorder. This is predicted placement, which
must agree with the real arm's weight-home inventory before it supports a claim.
"""
import argparse
import json
from types import SimpleNamespace


def inventory(model, percent):
    import numpy as np
    import flexgen.flex_opt as flex
    from flexgen.compression import CompressionConfig
    from flexgen.utils import ValueHolder
    cfg = flex.get_opt_config(model)
    comp = CompressionConfig(num_bits=4, group_size=64, group_dim=0, symmetric=False)
    policy = flex.Policy(1, 1, percent, 100-percent, 100, 0, 100, 0,
                         True, True, True, False, 1., False, comp, False, comp)
    env = SimpleNamespace(gpu=object(), cpu=object(), disk=object())
    records = []
    original = flex.init_weight_list

    def record(specs, policy, env):
        sizes = [np.prod(spec[0]) for spec in specs]
        cumulative = np.cumsum(sizes)
        for i, (shape, dtype, name) in enumerate(specs):
            middle = 100 * (cumulative[i] - sizes[i] / 2) / cumulative[-1]
            placement = flex.get_choice(middle, [0, 100-percent, percent], ['disk', 'cpu', 'gpu'])
            records.append(dict(name=name, shape=list(shape), placement=placement,
                                bytes=int(sizes[i] * np.dtype(dtype).itemsize)))
        return [None] * len(specs)

    flex.init_weight_list = record
    try:
        layers = [flex.InputEmbed(cfg, env, policy)]
        for i in range(cfg.num_hidden_layers):
            layers.extend([flex.SelfAttention(cfg, env, policy, i), flex.MLP(cfg, env, policy, i)])
        layers.append(flex.OutputEmbed(cfg, env, policy))
        for layer in layers:
            layer.init_weight(ValueHolder(), '/not-read/')
    finally:
        flex.init_weight_list = original
    return dict(percent=percent, source_prediction=True,
                by_device={d: sum(r['bytes'] for r in records if r['placement'] == d)
                           for d in ('cpu', 'gpu', 'disk')}, records=records)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', default='facebook/opt-30b')
    ap.add_argument('--percent', nargs='+', type=int, default=[50, 60, 66, 75, 76])
    args = ap.parse_args()
    print(json.dumps([inventory(args.model, p) for p in args.percent], indent=2))
