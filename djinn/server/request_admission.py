"""Event-loop-local admission before framed request bodies are buffered."""

import os


class RequestBudget:
    """Reserve a conservative body/copy allowance until dispatch has completed.

    This bounds ingress backing, not model or result memory. The selected model
    path uses small registration descriptors and tensor inputs. Large concrete
    registrations need explicit host budgets; a client semaphore is not admission.
    Methods have no suspension points and are called only on the server loop.
    """

    def __init__(self, capacity=None, max_body=None):
        self.capacity = int(capacity if capacity is not None else os.environ.get(
            "DJINN_REQUEST_BUFFER_BYTES", 8 * 1024**3))
        self.max_body = int(max_body if max_body is not None else os.environ.get(
            "DJINN_REQUEST_MAX_BYTES", 1024**3))
        if self.capacity <= 0 or not 0 < self.max_body <= 100 * 1024**3:
            raise ValueError("invalid framed request admission limits")
        self.used = 0
        self.peak = 0

    def reserve(self, length):
        if not 0 < length <= self.max_body:
            raise ValueError("request body exceeds configured admission limit")
        # StreamReader assembly, owned body, deserialized data and bounded scratch.
        charge = 4 * length + 2 * 1024**2
        if charge > self.capacity - self.used:
            raise RuntimeError("request buffer budget exhausted before body receipt")
        self.used += charge
        self.peak = max(self.peak, self.used)
        return charge

    def release(self, charge):
        if not 0 <= charge <= self.used:
            raise RuntimeError("invalid request budget release")
        self.used -= charge
