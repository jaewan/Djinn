"""Bounded metadata + complete CPU FP32 raw socket body, no tensor IPC."""
import json
import math
import struct

MAX_HEADER = 1024**2
MAX_BODY = 262144000


def _read_into(sock, buffer):
    view = memoryview(buffer)
    while view:
        count = sock.recv_into(view)
        if count == 0: raise EOFError("incomplete socket packet")
        view = view[count:]


def send_packet(sock, metadata, tensor=None):
    if type(metadata) is not dict or "_tensor" in metadata: raise ValueError("reserved packet header")
    head = dict(metadata)
    body = None
    if tensor is not None:
        import torch
        if not torch.is_tensor(tensor) or tensor.device.type != "cpu" or tensor.dtype != torch.float32 or not tensor.is_contiguous():
            raise ValueError("contiguous CPU FP32 socket body required")
        count = tensor.numel()*4
        if not 0 < count <= MAX_BODY: raise ValueError("socket body outside declared cap")
        head["_tensor"] = {"shape":list(tensor.shape), "dtype":"float32", "bytes":count}
        body = memoryview(tensor.detach().numpy()).cast("B")
    raw = json.dumps(head, separators=(",", ":"), allow_nan=False).encode()
    if not 0 < len(raw) <= MAX_HEADER: raise ValueError("metadata header outside cap")
    sock.sendall(struct.pack("!I",len(raw)))
    sock.sendall(raw)
    if body is not None: sock.sendall(body)


def recv_packet(sock):
    count = bytearray(4)
    _read_into(sock,count)
    size, = struct.unpack("!I",count)
    if not 0 < size <= MAX_HEADER: raise ValueError("metadata header outside cap")
    raw = bytearray(size)
    _read_into(sock,raw)
    def pairs(rows):
        result = {}
        for key,value in rows:
            if key in result: raise ValueError("duplicate metadata key")
            result[key]=value
        return result
    def invalid(value): raise ValueError("nonfinite metadata")
    head = json.loads(raw,object_pairs_hook=pairs,parse_constant=invalid)
    if type(head) is not dict: raise ValueError("metadata must be object")
    info = head.pop("_tensor",None)
    if info is None: return head,None
    if (type(info) is not dict or set(info) != {"shape","dtype","bytes"} or info["dtype"] != "float32"
        or type(info["shape"]) is not list or not 1 <= len(info["shape"]) <= 4
        or any(type(x) is not int or x < 1 for x in info["shape"])
        or type(info["bytes"]) is not int or not 0 < info["bytes"] <= MAX_BODY
        or math.prod(info["shape"])*4 != info["bytes"]):
        raise ValueError("malformed bounded tensor geometry")
    import torch
    # Allocate the final independent client storage once. recv_into fills it
    # completely before publication; there is no zero-initialized body bytearray
    # or frombuffer owner whose lifetime must be extended beyond this call.
    tensor = torch.empty(tuple(info["shape"]), dtype=torch.float32, device="cpu")
    _read_into(sock, memoryview(tensor.numpy()).cast("B"))
    return head,tensor
