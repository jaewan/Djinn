"""Real public TCP/A40 lost-reply, close, expiry, and restart qualification."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time
import traceback

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['DJINN_IMPORT_MODE'] = 'managed'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from transformers import GPT2LMHeadModel
from djinn.core.coordinator import CoordinatorConfig, DjinnCoordinator
from djinn.core.continuation_capture_client import ContinuationCaptureClient, ContinuationCaptureError
from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
from djinn.core.secure_serializer import SecureSerializer
from djinn.wire.transport.protocol import MessageType

CHECKPOINT = Path('/home/anna_yoon/.cache/huggingface/hub/models--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e')
torch.set_num_threads(1)


def exact(sock, n):
    data = bytearray()
    while len(data) < n:
        part = sock.recv(n-len(data))
        if not part: raise EOFError('incomplete response')
        data.extend(part)
    return bytes(data)


def rpc(port, kind, body):
    with socket.create_connection(('127.0.0.1',port),timeout=30) as sock:
        sock.settimeout(30)
        sock.sendall(bytes([kind])+struct.pack('>Q',len(body))+body)
        opcode, length = exact(sock,1)[0], struct.unpack('>Q',exact(sock,8))[0]
        if length > 8*1024**2: raise RuntimeError('response exceeds probe bound')
        response = exact(sock,length)
    if opcode == MessageType.ERROR:
        raise RuntimeError(str(SecureSerializer.deserialize_response(response)))
    if opcode != kind: raise RuntimeError('unexpected opcode')
    return (Codec.deserialize_execute_response(response) if kind == MessageType.EXECUTE_MODEL
            else SecureSerializer.deserialize_response(response))


def stop(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try: process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait(timeout=5)


def wait_worker(process,port):
    deadline = time.monotonic()+90
    while True:
        if process.poll() is not None: raise RuntimeError(f'worker exited: {process.returncode}')
        try:
            with socket.create_connection(('127.0.0.1',port),timeout=.2): return
        except OSError:
            if time.monotonic() >= deadline: raise TimeoutError('worker did not listen')
            time.sleep(.1)


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(1024*1024),b''): value.update(part)
    return value.hexdigest()


def manifest():
    paths = list((ROOT/'djinn').rglob('*.py')) + [Path(__file__), CHECKPOINT/'config.json',
                                                 CHECKPOINT/'model.safetensors']
    return {str(path):digest(path) for path in sorted(set(paths))}


def worker_entry(directory):
    path = directory/'scratch'/'worker-entry.py'
    path.write_text('''\
import asyncio,json,os
from pathlib import Path
from djinn.server.server import DjinnServer
from djinn.server.continuation_executor import ContinuationExecutor
from djinn.server.hybrid_executor import HybridExecutor
from djinn.core.model_execution_serializer import ModelExecutionSerializer
from djinn.wire.transport.protocol import MessageType
from djinn.wire.response_framing import abort_response
out=Path(os.environ['DJINN_CAPTURE_PROBE'])
original_capture=ContinuationExecutor._capture
def capture(self,adapter,inputs,owner,fingerprint,request):
    result=original_capture(self,adapter,inputs,owner,fingerprint,request)
    with (out/'captures.jsonl').open('a') as stream:
        stream.write(json.dumps({'session':owner,'role':request['role'],'cut':request['cut']})+'\\n')
    return result
ContinuationExecutor._capture=capture
original_execute=HybridExecutor.execute_with_lazy_outputs
async def execute(self,*args,**kwargs):
    result=await original_execute(self,*args,**kwargs)
    if kwargs.get('session_id') == 'cancel-capture':
        raise asyncio.CancelledError()
    return result
HybridExecutor.execute_with_lazy_outputs=execute
original_finish=DjinnServer._finish_capture_attempt
def finish(self,request,record,result,*,send=True):
    if record.identity.session_id != 'fail-serialize':
        return original_finish(self,request,record,result,send=send)
    original=ModelExecutionSerializer.serialize_execute_response_segments
    def fail(*_args,**_kwargs): raise ValueError('injected capture response serialization failure')
    ModelExecutionSerializer.serialize_execute_response_segments=staticmethod(fail)
    try: return original_finish(self,request,record,result,send=send)
    finally: ModelExecutionSerializer.serialize_execute_response_segments=staticmethod(original)
DjinnServer._finish_capture_attempt=finish
original_send=DjinnServer._write_ingress_response
async def send(self,writer,kind,body):
    marker=out/'dropped-reply'
    if kind == MessageType.EXECUTE_MODEL and not marker.exists():
        marker.write_text('dropped after the protected response was prepared')
        abort_response(writer)
        return
    return await original_send(self,writer,kind,body)
DjinnServer._write_ingress_response=send
from djinn.server.server_main import main
asyncio.run(main())
''')
    return path


def make_environment(directory):
    return dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES='0',
        DJINN_CAPTURE_PROBE=str(directory), DJINN_REQUEST_LIFETIME_V1='1',
        DJINN_DEPLOYMENT_PROFILE='model-v1', DJINN_SERIALIZE_GPU_EXECUTION='1',
        DJINN_REMOTE_TENSOR='0', DJINN_OFFLOOP_MODEL_LAUNCH='0', GENIE_ENABLE_QOS='false',
        GENIE_VMU_LAZY_TEXT_BACKING='true', GENIE_VMU_TEXT_CAP_GB='0.5', DJINN_TEXT_FIT_POLICY='allocator',
        GENIE_VMU_TEXT_RATIO='0.99', GENIE_VMU_DATA_RATIO='0.005', GENIE_VMU_STACK_RATIO='0.005',
        GENIE_VMU_SESSION_ARENA_MB='1', DJINN_EVAL_ALLOCATOR_BUDGET_GIB='3.0',
        DJINN_EVAL_ALLOCATOR_BUDGET_PATH=str(directory/'allocator-budget.json'),
        DJINN_EXECUTION_RESULT_RETENTION_SECONDS='1', DJINN_SESSION_LEASE_TIMEOUT_SECONDS='180',
        DJINN_KV_HOST_POOL_GB='0.05', DJINN_PERSISTENT_HOST_CAPACITY_GB='0.05',
        DJINN_HOST_PAYLOAD_LIMIT_BYTES=str(2*1024**3), DJINN_REQUEST_TIMEOUT_DEFAULT_MS='30000',
        DJINN_REQUEST_TIMEOUT_MAX_MS='30000', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')


def start(directory,entry,port,index):
    command = [sys.executable,'-B',str(entry),'--profile','model-v1','--worker-child',
        '--host','127.0.0.1','--port',str(port),'--gpu','0',
        '--registration-dtype','float32','--registration-attention','eager','--log-level','warning']
    with (directory/f'worker-{index}.log').open('w') as log:
        process = subprocess.Popen(command,cwd=ROOT,env=make_environment(directory),
                                   stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    wait_worker(process,port)
    response = rpc(port,MessageType.REGISTER_MODEL,SecureSerializer.serialize_request({
        'fingerprint':'perf-model', 'model_id':str(CHECKPOINT),
        'model_class':'transformers.models.gpt2.modeling_gpt2.GPT2LMHeadModel'}))
    if response.get('status') != 'success':
        stop(process);raise RuntimeError(f'registration failed: {response}')
    return process


async def exercise(directory,port):
    coordinator = DjinnCoordinator(CoordinatorConfig(node_id='capture-cpu',server_address=f'127.0.0.1:{port}'))
    sent = []
    original = coordinator._send_tcp_request
    async def remember(address,kind,body,**kwargs):
        if kind == MessageType.EXECUTE_MODEL: sent.append(body)
        return await original(address,kind,body,**kwargs)
    coordinator._send_tcp_request = remember
    client = await ContinuationCaptureClient.connect(coordinator,'lost-capture',1)
    donor_ids = [464, 3797, 764, 262, 9224, 547, 481, 13]
    recipient_ids = [464, 3797, 764, 262, 3290, 547, 481, 13]
    try:
        await client.capture('perf-model',{'input_ids':torch.tensor([donor_ids])},
                             cut=5,role='donor',handle_only=True)
        raise AssertionError('the lost reply was not injected')
    except (EOFError,ConnectionError,OSError,asyncio.IncompleteReadError):
        pass
    if not client.has_pending_capture: raise AssertionError('client lost its pending request')
    lost_payload = sent[0]
    _, donor = await client.retry()
    handle = donor['continuation']['handle']
    value, replay, status, _ = rpc(port,MessageType.EXECUTE_MODEL,lost_payload)
    if status != 'success' or value is not None or replay['continuation']['handle'] != handle:
        raise AssertionError('wire retry did not replay the same handle')
    _, _, _, extras = Codec.deserialize_execute_request(lost_payload)
    changed_metadata = {key:extras[key] for key in ('session_id','epoch','execution_phase',
                                                    'continuation','capture_attempt')}
    changed_payload = Codec.serialize_execute_request('perf-model',
        {'input_ids':torch.tensor([[7,8,9]])},extra_metadata=changed_metadata)
    _, changed, status, _ = rpc(port,MessageType.EXECUTE_MODEL,changed_payload)
    if status != 'error' or changed.get('error_code') != 'CAPTURE_ATTEMPT_ID_CONFLICT':
        raise AssertionError(f'changed retry was not refused: {changed}')

    _, recipient = await client.capture('perf-model',{'input_ids':torch.tensor([recipient_ids])},
        cut=5,role='recipient',options={'logits_reduction':'last_token'})
    recipient_payload = sent[-1]
    resume_metadata = {'session_id':'lost-capture','epoch':1,'execution_phase':'generic',
        'logits_reduction':'last_token','continuation':{'schema':'recipient-continuation/1',
        'op':'resume','handle':recipient['continuation']['handle'], 'update':'donor_all_channels','donor':handle}}
    payload = Codec.serialize_execute_request('perf-model',{},extra_metadata=resume_metadata)
    resumed, _, status, _ = rpc(port,MessageType.EXECUTE_MODEL,payload)
    if status != 'success': raise AssertionError('capture could not be resumed')

    model = GPT2LMHeadModel.from_pretrained(CHECKPOINT,local_files_only=True,
        attn_implementation='eager',torch_dtype=torch.float32).eval()
    hidden = []
    hook = model.transformer.h[5].register_forward_hook(
        lambda _m,_a,out:hidden.append(out[0][:,-1:,:].detach().clone()))
    with torch.inference_mode(): model(input_ids=torch.tensor([donor_ids]),use_cache=False)
    hook.remove()
    def patch(_m,_a,out):
        value=out[0].clone();value[:,-1:,:]=hidden[0]
        return (value,)+out[1:]
    hook = model.transformer.h[5].register_forward_hook(patch)
    with torch.inference_mode():
        expected = model(input_ids=torch.tensor([recipient_ids]),use_cache=False).logits[:,-1:,:]
    hook.remove()
    torch.testing.assert_close(resumed,expected,atol=2e-4,rtol=2e-4)
    max_error = float((resumed-expected).abs().max())
    del model
    closed = rpc(port,MessageType.CLOSE_SESSION,
        SecureSerializer.serialize_request({'session_id':'lost-capture','epoch':1}))
    if closed.get('status') != 'success': raise AssertionError(f'close failed: {closed}')
    _, after_close, status, _ = rpc(port,MessageType.EXECUTE_MODEL,recipient_payload)
    if status != 'error' or after_close.get('error_code') != 'CAPTURE_ATTEMPT_SESSION_CLOSED':
        raise AssertionError(f'dead handle was replayed: {after_close}')

    expiry = await ContinuationCaptureClient.connect(coordinator,'expires-capture',1)
    await expiry.capture('perf-model',{'input_ids':torch.tensor([[1,2,3]])},
                         cut=5,role='donor',handle_only=True)
    expiry_payload = sent[-1]
    await asyncio.sleep(1.5)
    _, expired, status, _ = rpc(port,MessageType.EXECUTE_MODEL,expiry_payload)
    if status != 'error' or expired.get('error_code') != 'CAPTURE_ATTEMPT_RESULT_EXPIRED':
        raise AssertionError(f'expired response was not fenced: {expired}')
    if expired['capture_attempt']['effect'] != 'committed': raise AssertionError('wrong expiry effect')
    close_expiry = rpc(port,MessageType.CLOSE_SESSION,
        SecureSerializer.serialize_request({'session_id':'expires-capture','epoch':1}))
    if close_expiry.get('status') != 'success': raise AssertionError('expiry session close failed')

    cancelled = await ContinuationCaptureClient.connect(coordinator,'cancel-capture',1)
    try:
        await cancelled.capture('perf-model',{'input_ids':torch.tensor([[1,2,3]])},
                                cut=5,role='donor',handle_only=True)
        raise AssertionError('capture cancellation was not surfaced')
    except ContinuationCaptureError as exc:
        if exc.code != 'REQUEST_CANCELLED' or exc.metrics['capture_attempt']['effect'] != 'not_committed':
            raise AssertionError(f'wrong cancellation outcome: {exc.code}: {exc.metrics}')
    cancelled_payload = sent[-1]
    _, cancelled_replay, status, _ = rpc(port,MessageType.EXECUTE_MODEL,cancelled_payload)
    if status != 'error' or cancelled_replay.get('error_code') != 'REQUEST_CANCELLED':
        raise AssertionError('cancelled attempt was not replayed as a refusal')
    close_cancel = rpc(port,MessageType.CLOSE_SESSION,
        SecureSerializer.serialize_request({'session_id':'cancel-capture','epoch':1}))
    if (close_cancel.get('status') != 'success' or close_cancel['closed'].get('persistent_states') != 0
            or close_cancel['closed'].get('continuation_records') != 0):
        raise AssertionError(f'cancelled GPU capture was not rolled back: {close_cancel}')

    unavailable = await ContinuationCaptureClient.connect(coordinator,'fail-serialize',1)
    try:
        await unavailable.capture('perf-model',{'input_ids':torch.tensor([[1,2,3]])},
                                  cut=5,role='donor',handle_only=True)
        raise AssertionError('capture response serialization failure was not surfaced')
    except ContinuationCaptureError as exc:
        if exc.code != 'CAPTURE_ATTEMPT_OUTPUT_UNAVAILABLE' or exc.metrics['capture_attempt']['effect'] != 'committed':
            raise AssertionError(f'wrong committed failure: {exc.code}: {exc.metrics}')
    failed_payload = sent[-1]
    _, failed_replay, status, _ = rpc(port,MessageType.EXECUTE_MODEL,failed_payload)
    if status != 'error' or failed_replay.get('error_code') != 'CAPTURE_ATTEMPT_RESULT_EXPIRED':
        raise AssertionError('committed unavailable result was reexecuted')
    await unavailable.acknowledge_unavailable()
    close_unavailable = rpc(port,MessageType.CLOSE_SESSION,
        SecureSerializer.serialize_request({'session_id':'fail-serialize','epoch':1}))
    if close_unavailable.get('status') != 'success' or close_unavailable['closed'].get('persistent_states') != 1:
        raise AssertionError('unavailable capture was not reclaimed on close')
    if torch.cuda.is_initialized(): raise AssertionError('client initialized CUDA')
    return {'lost_payload':lost_payload, 'worker_epoch':client.worker_epoch,
            'resume_max_abs_error':max_error, 'close':closed, 'expiry_close':close_expiry,
            'cancellation_close':close_cancel, 'committed_unavailable_close':close_unavailable}


def main():
    directory=Path(sys.argv[1]).resolve()
    before=manifest()
    (directory/'source-before.json').write_text(json.dumps(before,sort_keys=True)+'\n')
    with socket.socket() as reserved:
        reserved.bind(('127.0.0.1',0)); port=reserved.getsockname()[1]
    entry=worker_entry(directory)
    worker=None
    try:
        worker=start(directory,entry,port,0)
        result=asyncio.run(exercise(directory,port))
        stop(worker);worker=None
        worker=start(directory,entry,port,1)
        _, restarted, status, _ = rpc(port,MessageType.EXECUTE_MODEL,result.pop('lost_payload'))
        if status != 'error' or restarted.get('error_code') != 'CAPTURE_ATTEMPT_WORKER_CHANGED':
            raise AssertionError(f'worker restart was not fenced: {restarted}')
        traces=[json.loads(line) for line in (directory/'captures.jsonl').read_text().splitlines()]
        counts={name:sum(row['session']==name for row in traces)
                for name in ('lost-capture','expires-capture','cancel-capture','fail-serialize')}
        if counts != {'lost-capture':2,'expires-capture':1,'cancel-capture':1,'fail-serialize':1}:
            raise AssertionError(f'retry or restart launched another capture: {counts}')
        after=manifest()
        if before != after: raise AssertionError('source or checkpoint changed during qualification')
        (directory/'source-after.json').write_text(json.dumps(after,sort_keys=True)+'\n')
        result.update(status='passed',capture_counts=counts,worker_restart_code=restarted['error_code'],
                      lost_reply_replayed=True,changed_request_refused=True,closed_handle_refused=True,
                      expired_reply_refused=True,device_cancellation_rolled_back=True,
                      committed_serialization_failure_fenced=True,
                      client_cuda_initialized=torch.cuda.is_initialized())
        (directory/'result.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
        print(json.dumps(result,sort_keys=True),flush=True)
    except BaseException as exc:
        (directory/'failure.json').write_text(json.dumps({'error':repr(exc),'traceback':traceback.format_exc()},indent=2)+'\n')
        raise
    finally:
        stop(worker)


if __name__ == '__main__': main()
