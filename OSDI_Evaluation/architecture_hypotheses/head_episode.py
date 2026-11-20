"""Complete native two-stage probe. No Djinn runtime or performance-arm claim."""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / 'OSDI_Evaluation/resubmission_continuation'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def select(scores, baseline, candidates):
    import math
    if len(scores) != len(candidates) or not all(
            len(row) == 2 and all(math.isfinite(x) for x in row) for row in scores):
        raise ValueError('incomplete or nonfinite exploration')
    effects = [(row[0]-row[1])-(baseline[0]-baseline[1]) for row in scores]
    indices = sorted(range(len(effects)), key=lambda i: (-effects[i], candidates[i]))[:3]
    return [candidates[i] for i in indices], effects


def worker(conn, out, device, visible, tiny):
    os.environ['CUDA_VISIBLE_DEVICES'] = visible if device == 'cuda' else ''
    try:
        import torch
        import transformers
        from torch.utils._python_dispatch import TorchDispatchMode
        sys.path.insert(0, str(REFERENCE))
        import head_patching_reference as ref
        from head_patching_screen import cases, native_capture, native_patch
        torch.set_num_threads(1)
        torch.manual_seed(60921)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        protocol = json.loads((REFERENCE/'head_patching_protocol.json').read_text())
        upstream=Path(transformers.models.gpt2.modeling_gpt2.__file__)
        (Path(out)/'source'/'modeling_gpt2.py').write_bytes(upstream.read_bytes())
        phase, counts, spans, snapshots = 'load', {}, {}, {}

        class Census(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                counts.setdefault(phase, Counter())[str(func)] += 1
                return func(*args, **(kwargs or {}))

        def sync():
            if device == 'cuda': torch.cuda.synchronize()

        @contextmanager
        def stage(name):
            nonlocal phase
            phase = name
            sync()
            start = time.perf_counter()
            with Census(): yield
            sync()
            spans[name] = (time.perf_counter()-start)*1000

        def inventory(values):
            storages = {}
            descriptors = []
            for label, table in values.items():
                for index, value in table.items():
                    storage = value.untyped_storage()
                    storages[(str(value.device), storage._cdata)] = storage.nbytes()
                    descriptors.append(dict(label=label, index=index, shape=list(value.shape),
                        stride=list(value.stride()), offset=value.storage_offset(),
                        device=str(value.device), dtype=str(value.dtype)))
            return dict(unique_bytes=sum(storages.values()), storage_count=len(storages),
                cuda_allocated=torch.cuda.memory_allocated() if device == 'cuda' else 0,
                cuda_reserved=torch.cuda.memory_reserved() if device == 'cuda' else 0,
                descriptors=descriptors)

        with stage('load'):
            if tiny:
                model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
                    n_layer=2, n_head=2, n_embd=16, n_positions=32, vocab_size=64,
                    attn_implementation='eager')).eval().to(device)
                case = dict(id=0, clean_ids=[1,2,3,4], corrupt_ids=[1,2,2,4], answer_ids=[5,6])
            else:
                tokenizer = transformers.AutoTokenizer.from_pretrained(protocol['snapshot'], local_files_only=True)
                case = cases(protocol, tokenizer)[0]
                model = transformers.AutoModelForCausalLM.from_pretrained(protocol['snapshot'],
                    local_files_only=True, torch_dtype=torch.float32,
                    attn_implementation='eager').eval().to(device)
        ids = torch.tensor([case['corrupt_ids']], device=device)
        clean_ids = torch.tensor([case['clean_ids']], device=device)
        answers = case['answer_ids']
        candidates = [[l,h] for l in range(model.config.n_layer) for h in range(model.config.n_head)]
        original_hooks = sum(len(m._forward_pre_hooks) for m in model.modules())
        with stage('capture'):
            clean_scores, clean_prefixes, donors = ref.capture(model, clean_ids, score_ids=answers)
            del clean_prefixes
            corrupt_scores, prefixes, unused_donors = ref.capture(model, ids, score_ids=answers)
            del unused_donors
        snapshots['captured'] = inventory(dict(prefixes=prefixes, donors=donors))
        original_values = {kind: {k:v.clone() for k,v in table.items()}
                           for kind, table in dict(prefixes=prefixes, donors=donors).items()}
        with stage('explore'):
            # All candidates known now; batch every head of one layer together.
            rows = []
            for layer in range(model.config.n_layer):
                patches = [[(layer,h)] for h in range(model.config.n_head)]
                rows.extend(ref.full_replay(model, ids, prefixes, donors, patches,
                                           score_ids=answers).tolist())
        exploration = dict(case=case, candidates=candidates, scores=rows,
                           baseline=corrupt_scores[0].tolist())
        exploration['digest'] = digest(exploration)
        snapshots['after_explore'] = inventory(dict(prefixes=prefixes, donors=donors))
        conn.send(exploration)
        command = conn.recv()
        expected, effects = select(rows, exploration['baseline'], candidates)
        if command != dict(kind='apply_selected', selection=expected, exploration_digest=exploration['digest']):
            raise ValueError('selection/provenance mismatch')
        with stage('selected'):
            selected_scores = ref.full_replay(model, ids, prefixes, donors,
                                             [expected], score_ids=answers)
        conn.send(dict(scores=selected_scores.tolist()))
        snapshots['after_selected'] = inventory(dict(prefixes=prefixes, donors=donors))

        # Independent full-forward oracle; no reference capture/prefix substitution.
        # Separate from the application stages and never used for selection.
        with stage('oracle'):
            _, oracle_donors = native_capture(model, clean_ids)
            oracle_rows = []
            for candidate in candidates:
                full = native_patch(model, ids, oracle_donors, [candidate])
                oracle_rows.append(full[0,-1,answers])
            oracle_grid = torch.stack(oracle_rows)
            primary_grid = torch.tensor(rows)
            torch.testing.assert_close(primary_grid, oracle_grid, rtol=1e-4, atol=1e-5)
            oracle_full = native_patch(model, ids, oracle_donors, expected)
            primary_full = ref.full_replay(model, ids, prefixes, donors, [expected])
            torch.testing.assert_close(primary_full, oracle_full, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(selected_scores, oracle_full[:,-1,answers], rtol=1e-4, atol=1e-5)
            oracle_selected, _ = select(oracle_grid.tolist(), exploration['baseline'], candidates)
            if oracle_selected != expected: raise AssertionError('oracle ranking changed selected heads')
        unchanged = all(torch.equal(v, original_values[kind][k])
                        for kind, table in dict(prefixes=prefixes, donors=donors).items()
                        for k,v in table.items())
        assert unchanged
        assert sum(len(m._forward_pre_hooks) for m in model.modules()) == original_hooks
        torch.save(dict(primary_grid=primary_grid, oracle_grid=oracle_grid,
                        primary_full=primary_full, oracle_full=oracle_full), Path(out)/'outputs.pt')
        with stage('close'):
            prefixes.clear(); donors.clear(); original_values.clear(); oracle_donors.clear()
        snapshots['closed'] = inventory(dict(prefixes=prefixes, donors=donors))
        result = dict(passed=True, tiny=tiny, device=device, case=case,
            versions=dict(torch=torch.__version__, transformers=transformers.__version__),
            exploration=exploration, selection=command, effects=effects,
            selected_scores=selected_scores.tolist(), clean_scores=clean_scores.tolist(),
            selected_effect=float((selected_scores[0,0]-selected_scores[0,1]).double())-
                            (exploration['baseline'][0]-exploration['baseline'][1]),
            full_composite_exact=torch.equal(primary_full,oracle_full),
            grid_exact=torch.equal(primary_grid,oracle_grid),
            grid_max_abs_error=float((primary_grid-oracle_grid).abs().max()),
            full_max_abs_error=float((primary_full-oracle_full).abs().max()),
            retained_originals_unchanged=unchanged, hooks_removed=True,
            state=snapshots, diagnostic_stage_ms=spans, native_operator_counts=counts,
            timing_scope='one instrumented native episode; no comparative latency claim',
            placement='reference explicitly retains captured values on CPU; not a GPU-density experiment',
            closure_scope='captured state tables empty; model and diagnostic outputs remain')
        (Path(out)/'worker.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        conn.send(dict(kind='complete', passed=True))
    except BaseException:
        error=traceback.format_exc()
        (Path(out)/'failure.txt').write_text(error)
        conn.send(dict(error=error))
        raise
    finally:
        conn.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    p.add_argument('--tiny', action='store_true')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    sources=[Path(__file__),REFERENCE/'head_patching_reference.py',REFERENCE/'head_patching_screen.py',
             REFERENCE/'head_patching_protocol.json']
    frozen=a.out/'source'; frozen.mkdir()
    hashes={}
    for path in sources:
        raw=path.read_bytes(); (frozen/path.name).write_bytes(raw)
        hashes[str(path)]=hashlib.sha256(raw).hexdigest()
    checkpoint={}
    if not a.tiny:
        protocol=json.loads((REFERENCE/'head_patching_protocol.json').read_text())
        for path in sorted(Path(protocol['snapshot']).iterdir()):
            if path.is_file():
                h=hashlib.sha256()
                with path.open('rb') as stream:
                    for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
                checkpoint[path.name]=dict(bytes=path.stat().st_size,sha256=h.hexdigest())
    (a.out/'contract.json').write_text(json.dumps(dict(case_id=0, selection='top three individual signed effects; lexicographic ties',
        tolerance=dict(rtol=1e-4,atol=1e-5), scope='one development-case feasibility episode, not confirmation or circuit discovery',
        batch='all heads per layer', device=a.device,tiny=a.tiny,source_hashes=hashes,
        checkpoint_files=checkpoint),indent=2)+'\n')
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','0')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    assert not torch.cuda.is_initialized() and torch.cuda.device_count()==0
    ctx=mp.get_context('spawn'); parent,child=ctx.Pipe()
    process=ctx.Process(target=worker,args=(child,str(a.out),a.device,visible,a.tiny))
    process.start(); child.close()
    def receive():
        if not parent.poll(900): raise TimeoutError('worker response deadline')
        response=parent.recv()
        if 'error' in response: raise RuntimeError(response['error'])
        return response
    start=time.perf_counter()
    try:
        exploration=receive()
        selected,effects=select(exploration['scores'],exploration['baseline'],exploration['candidates'])
        command=dict(kind='apply_selected',selection=selected,exploration_digest=exploration['digest'])
        parent.send(command)
        result=receive()
        response_ms=(time.perf_counter()-start)*1000
        assert receive()==dict(kind='complete',passed=True)
        process.join(10)
        if process.exitcode!=0: raise RuntimeError('worker did not exit cleanly')
        assert not torch.cuda.is_initialized()
        (a.out/'client.json').write_text(json.dumps(dict(pid=os.getpid(),worker_pid=process.pid,
            cuda_initialized=False,decision=command,result=result,including_worker_start_load_capture_response_ms=response_ms,
            transport='local multiprocessing Pipe; no Djinn or network qualification'),indent=2)+'\n')
        print(json.dumps(dict(passed=True,out=str(a.out),selected=selected)))
    finally:
        parent.close()
        if process.is_alive(): process.terminate(); process.join(10)


if __name__=='__main__': main()
