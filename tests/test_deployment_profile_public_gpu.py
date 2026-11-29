"""Small, explicitly enabled public supervisor/worker profile qualification.

Run with DJINN_TEST_PUBLIC_PROFILE_GPU=1 on an otherwise reserved CUDA device.
The default collection skips hardware work. This gate uses no model/download,
and the fresh client has CUDA hidden and initialization forbidden.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import psutil
import pytest

from tests.test_package_public_contract import installed_package, run_isolated  # noqa: F401


ROOT = Path(__file__).resolve().parents[1]
GPU_OPT_IN = os.environ.get("DJINN_TEST_PUBLIC_PROFILE_GPU") == "1"


def _isolated_environment():
    # Deployment knobs from another acquisition must not select this test's
    # routes or hooks. Keep ordinary executable/library paths and device access.
    return {key: value for key, value in os.environ.items()
            if not key.startswith(("DJINN_", "GENIE_"))}


def _still_owned(process):
    try:
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return False


@contextmanager
def public_profile_worker(tmp_path, profile, *, extra_env=None, startup_timeout=60):
    """Launch only this test's public server and reap its exact descendants.

    WorkerSupervisor starts its worker in a separate process group. Track
    process creation identity while its parent is alive; killing only the
    public listener's group would otherwise leave the GPU worker behind.
    """
    directory = Path(tmp_path) / profile
    directory.mkdir()
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    environment = dict(
        _isolated_environment(), PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        GENIE_VMU_LAZY_TEXT_BACKING="true", GENIE_VMU_TEXT_CAP_GB="0.25",
        DJINN_REMOTE_TENSOR_MAX_BYTES=str(16 << 20),
        DJINN_REMOTE_TENSOR_WORKER_BYTES=str(64 << 20),
        DJINN_REMOTE_TENSOR_HOST_BYTES=str(64 << 20),
        DJINN_HOST_PAYLOAD_LIMIT_BYTES=str(64 << 20),
        DJINN_REMOTE_REGION_EXECUTOR="fx",
        DJINN_SESSION_LEASE_TIMEOUT_SECONDS="30",
        DJINN_SESSION_LEASE_MONITOR_INTERVAL_SECONDS="1",
        DJINN_OWNED_QUALIFICATION=str(directory),
    )
    environment.update(extra_env or {})
    command = [sys.executable, "-B", "-m", "djinn.server.server_main",
               "--profile", profile, "--host", "127.0.0.1", "--port", str(port),
               "--gpu", os.environ.get("DJINN_TEST_GPU", "0")]
    log_path = directory / "worker.log"
    owned = {}
    process = None

    def remember_descendants():
        if process is None:
            return
        try:
            parent = psutil.Process(process.pid)
            for child in parent.children(recursive=True):
                owned[(child.pid, child.create_time())] = child
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            pass

    try:
        with log_path.open("w") as stream:
            process = subprocess.Popen(command, cwd=ROOT, env=environment,
                                       stdout=stream, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
        deadline = time.monotonic() + startup_timeout
        while True:
            remember_descendants()
            assert process.poll() is None, "worker startup failed:\n" + log_path.read_text()[-12000:]
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                    break
            except OSError:
                assert time.monotonic() < deadline, "worker startup timed out:\n" + log_path.read_text()[-12000:]
                time.sleep(0.05)
        remember_descendants()
        assert owned, "public supervisor has no recorded child process"
        yield SimpleNamespace(address=f"127.0.0.1:{port}", process=process,
                              log_path=log_path, directory=directory,
                              worker_pids=tuple(pid for pid, _ in owned))
    finally:
        remember_descendants()
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        survivors = [child for child in owned.values() if _still_owned(child)]
        for child in survivors:
            try:
                # is_running checks the stored creation time against PID reuse.
                if _still_owned(child):
                    if os.getpgid(child.pid) == child.pid:
                        os.killpg(child.pid, signal.SIGTERM)
                    else:
                        child.terminate()
            except ProcessLookupError:
                pass
        _, survivors = psutil.wait_procs(survivors, timeout=3)
        for child in survivors:
            try:
                if _still_owned(child):
                    if os.getpgid(child.pid) == child.pid:
                        os.killpg(child.pid, signal.SIGKILL)
                    else:
                        child.kill()
            except ProcessLookupError:
                pass
        psutil.wait_procs(survivors, timeout=3)
        remaining = [child.pid for child in owned.values() if _still_owned(child)]
        (directory / "cleanup.json").write_text(json.dumps(dict(
            supervisor_pid=None if process is None else process.pid,
            supervisor_returncode=None if process is None else process.poll(),
            descendants=[dict(pid=pid, created=created) for pid, created in owned],
            remaining=remaining,
        ), indent=2) + "\n")
        assert not remaining, f"test-owned worker processes survived cleanup: {remaining}"


def run_gpu_free_client(worker, code, *, arguments=(), timeout=20):
    """Run a fresh source client at a foreign cwd; caller asserts its outcomes."""
    prelude = "import sys; sys.path.insert(0, " + repr(str(ROOT)) + ")\n"
    environment = dict(_isolated_environment(), CUDA_VISIBLE_DEVICES="",
                       PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", prelude + code,
         worker.address, *map(str, arguments)],
        cwd=worker.directory, env=environment, capture_output=True, text=True,
        timeout=timeout,
    )
    (worker.directory / "client.stdout").write_text(result.stdout)
    (worker.directory / "client.stderr").write_text(result.stderr)
    assert result.returncode == 0, (result.stdout + result.stderr
                                  + "\nWORKER:\n" + worker.log_path.read_text()[-12000:])
    return result


@pytest.mark.parametrize("profile", ["compatibility", "managed-tensor-v1", "model-v1"])
def test_installed_profile_cli_preserves_child_contract_without_cuda(installed_package, profile):
    root, installed = installed_package
    run_isolated(r'''
import asyncio, importlib.abc, os, pathlib, sys, torch
for key in list(os.environ):
    if key.startswith(('DJINN_', 'GENIE_')):
        del os.environ[key]
sys.path.insert(0, sys.argv[1])
expected = sys.argv[2]
def forbidden(*args, **kwargs):
    raise AssertionError('profile bootstrap initialized CUDA')
torch.cuda._lazy_init = forbidden
class RejectEvaluators(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'OSDI_Evaluation':
            raise AssertionError('installed bootstrap requires evaluation sources')
sys.meta_path.insert(0, RejectEvaluators())
from djinn.server import server_main, worker_supervisor
from djinn.core.deployment_profile import configured_profile
seen = []
async def supervised(**kwargs):
    supervisor = worker_supervisor.WorkerSupervisor(
        public_host=kwargs['host'], public_port=kwargs['port'],
        child_arguments=kwargs['child_arguments'])
    manifest = supervisor.deployment_profile.manifest()
    assert manifest == configured_profile().manifest()
    assert manifest['name'] == expected
    child = supervisor.child_arguments
    assert child[child.index('--profile') + 1] == expected
    assert '--worker-child' in child
    assert supervisor.generation is None
    seen.append(manifest)
worker_supervisor.run_supervisor = supervised
sys.argv = ['installed-server', '--profile', expected, '--port', '5556']
asyncio.run(server_main.main())
assert len(seen) == 1
if expected == 'compatibility':
    assert seen[0]['request_lifetime_v1'] is False
    assert 'DJINN_REQUEST_LIFETIME_V1' not in os.environ
    assert 'DJINN_REMOTE_TENSOR' not in os.environ
else:
    assert seen[0]['request_lifetime_v1'] is True
    assert seen[0]['serialized_gpu'] is True
    assert os.environ['DJINN_REMOTE_TENSOR'] == ('1' if expected == 'managed-tensor-v1' else '0')
    os.environ['DJINN_REQUEST_LIFETIME_V1'] = '0'
    try:
        asyncio.run(server_main.main())
    except ValueError:
        pass
    else:
        raise AssertionError('explicit contradictory ownership flag accepted')
    assert len(seen) == 1, 'invalid profile reached supervisor construction'
assert not torch.cuda.is_initialized()
for name, module in list(sys.modules.items()):
    if name == 'djinn' or name.startswith('djinn.'):
        path = getattr(module, '__file__', None)
        if path:
            assert pathlib.Path(path).resolve().is_relative_to(pathlib.Path(sys.path[0]))
''', installed, profile, cwd=root)


@pytest.mark.gpu
@pytest.mark.skipif(not GPU_OPT_IN, reason="set DJINN_TEST_PUBLIC_PROFILE_GPU=1 for the public CUDA gate")
def test_managed_profile_public_ownership_and_negotiation(tmp_path):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("public profile gate requires a real CUDA worker")
    with public_profile_worker(tmp_path, "managed-tensor-v1") as worker:
        result = run_gpu_free_client(worker, r'''
import json, pathlib, socket, struct, sys, torch
def forbidden(*args, **kwargs):
    raise AssertionError('GPU-free client initialized CUDA')
torch.cuda._lazy_init = forbidden
from djinn import RemoteTensorPlan, RemoteTensorSession
from djinn.core.secure_serializer import SecureSerializer
from djinn.wire.transport.protocol import MessageType, SubgraphReplyType
address = sys.argv[1]
host, port = address.rsplit(':', 1)
def exact(sock, size):
    data = bytearray()
    while len(data) < size:
        value = sock.recv(size - len(data))
        if not value:
            raise EOFError('incomplete public response')
        data.extend(value)
    return bytes(data)
def request(opcode, body=None, *, refused=False):
    payload = SecureSerializer.serialize_request({}) if body is None else body
    with socket.create_connection((host, int(port)), timeout=5) as sock:
        # A declared but absent large body proves profile refusal precedes decode.
        size = 1 << 40 if refused else len(payload)
        sock.sendall(bytes([opcode]) + struct.pack('>Q', size))
        if not refused:
            sock.sendall(payload)
        kind = exact(sock, 1)[0]
        if opcode == MessageType.EXECUTE_SUBGRAPH:
            assert kind == SubgraphReplyType.ERROR
            length = struct.unpack('>I', exact(sock, 4))[0]
            assert length < 4096
            return {'code': exact(sock, length).decode().split(':', 1)[0]}
        length = struct.unpack('>Q', exact(sock, 8))[0]
        assert length < 4 << 20
        result = SecureSerializer.deserialize_response(exact(sock, length))
        assert kind == (MessageType.ERROR if refused else opcode)
        return result

capabilities = request(MessageType.GET_CAPABILITIES)
assert capabilities['status'] == 'success'
manifest = capabilities['deployment_profile']
assert manifest['schema'] == 'djinn.deployment-profile/1'
assert manifest['name'] == 'managed-tensor-v1'
assert manifest['request_lifetime_v1'] is True and manifest['serialized_gpu'] is True
assert manifest['routes']['REMOTE_TENSOR']['disposition'] == 'enabled'
assert manifest['routes']['EXECUTE_MODEL']['disposition'] == 'profile_refused'
for opcode in (MessageType.REGISTER_MODEL, MessageType.EXECUTE_MODEL,
               MessageType.EXECUTE_SUBGRAPH, MessageType.PERSIST_STATE):
    assert request(opcode, refused=True)['code'] == 'PROFILE_UNSUPPORTED'

publisher = RemoteTensorSession(address, timeout=5, expected_max_bytes=16 << 20,
                                expected_profile='managed-tensor-v1')
consumer = RemoteTensorSession(address, timeout=5, expected_max_bytes=16 << 20,
                               expected_profile='managed-tensor-v1')
checks = {}
try:
    assert publisher.deployment_profile == consumer.deployment_profile == manifest
    assert publisher.execution_device.startswith('cuda')
    shared_cpu = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    shared, capability = publisher.publish_immutable(shared_cpu)
    survivor = consumer.attach_shared(capability)
    assert shared.storage_id == survivor.storage_id
    private_cpu = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    base = publisher.tensor(private_cpu)
    view = base.t()
    assert view.storage_id == base.storage_id
    assert publisher.release(base) == 1
    assert view.add_(3) is view
    expected = private_cpu.t() + 3
    assert torch.equal(view.materialize(), expected)
    plan = RemoteTensorPlan.capture(publisher, lambda value: value + 1, view)
    assert torch.equal(plan.observe(publisher, view), expected + 1)
    first_park = publisher.park()
    assert shared.storage_id in first_park['blocked_shared']
    second_park = consumer.park()
    assert not second_park['failed_storages']
    assert second_park['stats']['resident_tensor_bytes'] == 0
    assert second_park['stats']['parked_tensor_bytes'] == 320
    # Reading one owner's shared dependency must not restore unrelated private data.
    assert torch.equal(survivor.materialize(), shared_cpu)
    partial = consumer.stats()
    assert partial['resident_tensor_bytes'] == 256
    assert partial['parked_tensor_bytes'] == partial['host_reserved_bytes'] == 64
    assert not publisher.restore()['failed_storages']
    assert torch.equal(view.materialize(), expected)
    checks['restored'] = publisher.stats()
    publisher.close()
    assert torch.equal(survivor.materialize(), shared_cpu)
    remaining = consumer.stats()
    assert remaining['handles'] == 1 and remaining['unique_tensor_bytes'] == 256
    checks['survivor'] = remaining
    assert consumer.park()['stats']['parked_tensor_bytes'] == 256
finally:
    publisher.close()
    consumer.close()
with RemoteTensorSession(address, timeout=5, expected_profile='managed-tensor-v1') as inspector:
    drained = inspector.stats()
    for key in ('handles', 'unique_tensor_bytes', 'resident_tensor_bytes',
                'parked_tensor_bytes', 'host_reserved_bytes', 'shared_storages'):
        assert drained[key] == 0, (key, drained)
    checks['drained'] = drained
after = request(MessageType.GET_CAPABILITIES)
assert after['worker_process_epoch'] == capabilities['worker_process_epoch']
assert after['deployment_profile'] == manifest
assert not torch.cuda.is_initialized()
assert not any(name == 'djinn.server' or name.startswith('djinn.server.') for name in sys.modules)
checks.update(profile=manifest['name'], cuda_initialized=False, source='public_supervisor_worker')
pathlib.Path('qualification.json').write_text(json.dumps(checks, indent=2) + '\n')
print(json.dumps({'profile': manifest['name'], 'cuda_initialized': False,
                  'managed_drained': True, 'worker_pid': drained['pid']}))
''')
        record = json.loads(result.stdout.strip().splitlines()[-1])
        assert record["managed_drained"]
        assert record["worker_pid"] in worker.worker_pids, "connected to a different worker process"
