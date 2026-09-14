"""DPDK transport -- **NOT FUNCTIONAL**. Present as an interface sketch only.

This module has never worked. It loads `./libgenie_transport.so`, which does not
exist in this repository or anywhere on the systems this project has run on, and
`receive()` was never implemented.

It previously advertised "~100 Gbps (zero-copy)" and "~5-20 us" in this
docstring. Those numbers were never measured, by anything, and are removed rather
than corrected: there is no implementation to attribute a number to.

What DPDK would actually require here, from a verified survey of this host
(`DJINN_ZERO_COPY_NETWORKING_PORTABILITY_NOTE.md`): binding a NIC to `vfio-pci`,
which on the current machine removes the only default route and takes the host
off the network; hugepages, which are not configured; root; and a userspace TCP
stack, because DPDK delivers raw packets rather than a byte stream. The same note
records that at every plausible link speed the wire time for a continuation
exceeds the copy time such a transport would eliminate.

`is_available()` returns False because the library cannot be loaded, so the
coordinator will not select this transport. The methods below fail closed anyway,
because a transport that silently returns None from `receive()` is worse than one
that refuses.
"""

import ctypes
from .base import Transport

class DPDKTransport(Transport):
    """DPDK transport via C++ data plane."""
    
    def __init__(self, config):
        self.config = config
        self.lib = None
        self.handle = None
        
    @property
    def name(self) -> str:
        return "DPDK"
    
    async def initialize(self) -> bool:
        """Load the C++ library and initialise DPDK. Always fails: no such library."""
        try:
            # Load shared library
            self.lib = ctypes.CDLL('./libgenie_transport.so')
            
            # Setup function signatures
            self.lib.genie_transport_create.restype = ctypes.c_void_p
            self.lib.genie_transport_create.argtypes = [ctypes.c_char_p]
            
            self.lib.genie_transport_send.restype = ctypes.c_int
            self.lib.genie_transport_send.argtypes = [
                ctypes.c_void_p,  # handle
                ctypes.c_void_p,  # gpu_ptr
                ctypes.c_size_t,  # size
                ctypes.c_char_p,  # target
            ]
            
            # Create transport
            import json
            config_json = json.dumps({
                'data_port': self.config.data_port,
                'mtu': 9000,  # Jumbo frames
            }).encode()
            
            self.handle = self.lib.genie_transport_create(config_json)
            
            return self.handle is not None
            
        except Exception as e:
            print(f"DPDK initialization failed: {e}")
            return False
    
    async def send(self, tensor, target, transfer_id, metadata):
        """Send via DPDK (zero-copy if GPU)."""
        if not tensor.is_cuda:
            # DPDK only for GPU tensors
            return False
        
        if not self.handle:
            return False
        
        # Call C++ function
        result = self.lib.genie_transport_send(
            self.handle,
            ctypes.c_void_p(tensor.data_ptr()),
            tensor.numel() * tensor.element_size(),
            target.encode()
        )
        
        return result == 0
    
    async def receive(self, transfer_id, metadata):
        """Never implemented. Fails closed rather than returning None silently."""
        raise NotImplementedError(
            "DPDKTransport.receive was never implemented; this transport is a "
            "non-functional interface sketch. See the module docstring."
        )
    
    def is_available(self) -> bool:
        """Check if DPDK + GPUDev are available."""
        try:
            ctypes.CDLL('./libgenie_transport.so')
            return True
        except Exception:
            return False