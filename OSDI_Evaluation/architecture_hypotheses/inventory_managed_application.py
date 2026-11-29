"""Static compatibility inventory of frozen application graphs; no GPU execution."""
import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


def inventory(graph_root, contract):
    tree = ast.parse(contract.read_text())
    assignments = {n.targets[0].id: n.value for n in tree.body
                   if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    # Accept only the currently declared literal allowlist, never evaluate code.
    expression = assignments['ALLOWED']
    assert isinstance(expression, ast.Call) and expression.func.id == 'frozenset'
    split = expression.args[0]
    assert isinstance(split, ast.Call) and split.func.attr == 'split'
    allowed = set(ast.literal_eval(split.func.value).split())
    limit = ast.literal_eval(assignments['MAX_GROUP_OPS'])
    files = [contract, graph_root/'capture.json', graph_root/'intervention.json', graph_root/'result.json']
    metadata = json.loads(files[-1].read_text())['state_metadata']
    graphs = {}
    for path in files[1:3]:
        nodes = json.loads(path.read_text())['nodes']
        operators = Counter(n['target'] for n in nodes if n['op'] == 'call_function')
        aten_calls = sum(count for name, count in operators.items() if name.startswith('aten.'))
        graphs[path.stem] = dict(total_nodes=len(nodes),
            node_kinds=dict(Counter(n['op'] for n in nodes)), operators=dict(operators),
            unadmitted_aten={name: count for name, count in operators.items()
                             if name.startswith('aten.') and name not in allowed},
            non_aten={name: count for name, count in operators.items() if not name.startswith('aten.')},
            aten_calls=aten_calls, group_limit=limit,
            arithmetic_partition_lower_bound=math.ceil(aten_calls/limit))
    sizes = {'torch.float32': 4, 'torch.int64': 8, 'torch.bool': 1}
    return dict(schema='djinn.application-compatibility-inventory/1',
        scope='Static saved-graph inventory; not successful managed execution or a fit proof.',
        sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        graphs=graphs, state_tensor_count=len(metadata),
        state_dtypes=dict(Counter(v['dtype'] for v in metadata.values())),
        logical_state_bytes=sum(math.prod(v['shape'])*sizes[v['dtype']] for v in metadata.values()),
        caveats=['Logical state bytes do not deduplicate aliases or measure allocator/workspace peaks.',
                 'Partition count ignores liveness, aliases, outputs, graph effects and protocol limits.',
                 'Captured composite sites are fixed; this does not inventory every later client choice.',
                 'Token/index/mask and intermediate dtypes need separate target-aware qualification.'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--graphs', type=Path, default=Path('artifacts/cuda_region_20260921/capture_v9'))
    parser.add_argument('--contract', type=Path, default=Path('djinn/core/remote_tensor_contract.py'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = inventory(args.graphs, args.contract)
    result['inventory_source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as output:
        json.dump(result, output, indent=2)
        output.write('\n')
    print(json.dumps({name: dict(unadmitted_aten=len(g['unadmitted_aten']),
        aten_calls=g['aten_calls'], partition_lower_bound=g['arithmetic_partition_lower_bound'])
        for name, g in result['graphs'].items()}))


if __name__ == '__main__':
    main()
