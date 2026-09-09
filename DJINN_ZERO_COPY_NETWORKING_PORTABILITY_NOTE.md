# Zero-copy networking: what is impossible here, and what to test elsewhere

Date: 2026-08-16. Status: **analysis and measurement, not an experiment.** No
protocol was frozen because nothing was optimized; this records what the machine
can and cannot do so the question is not reopened from scratch, and so the
promising options can be tested in an environment that supports them.

## 1. The measurement that decides the naive approach

The appealing idea is: have the kernel receive TCP payload directly into a CUDA
page-locked buffer, so neither the kernel→user copy nor the pageable-memory
bounce is paid.

Measured on this A40, 4.16 MiB region:

| operation | cost |
|---|---|
| `cudaHostRegister` + `cudaHostUnregister`, stable already-faulted pages | **0.245 ms** |
| D2H into pageable host memory | 0.746 ms (7.25 GB/s) |
| D2H into pinned host memory | **0.181 ms (24.1 GB/s)** |
| the pinning win being chased | **0.565 ms** |
| H2D from pageable | 0.468 ms |
| H2D from pinned | **0.188 ms** |

**Correction to a figure this note previously carried.** An earlier measurement
reported the register/unregister cycle at 1.569 ms and concluded registration
cost 2.2× the copy it saved. That measurement was confounded: the loop created a
fresh `mmap` on every iteration, so it timed `mmap` + first-touch page faults +
register + unregister. Isolated on a stable, already-faulted region the cycle is
**0.245 ms** — about **43% of the 0.565 ms pinning win**, not 220% of it. An
independent registration-cost curve agrees: ~55 µs fixed driver floor plus a
linear ~44 µs/MiB.

So per-receive registration is **not** cost-prohibitive. It is ruled out for a
different and stronger reason:

> **A registration does not follow the pages.** `cudaHostRegister` snapshots the
> VA→PA translation via `get_user_pages()` and installs **no MMU notifier**. If
> the physical backing of that VA changes afterwards, CUDA keeps using the old
> physical pages — and returns `cudaSuccess` while doing it. Demonstrated
> directly: register, `madvise(MADV_DONTNEED)`, write new bytes, `cudaMemcpy` H2D
> → the GPU reads the **stale** data, no error. The GUP reference keeps the old
> pages alive, so it never faults; it is a permanent silent alias.

For `TCP_ZEROCOPY_RECEIVE` that re-backing is the *normal* case, not an edge case:
every `getsockopt` call zaps the PTEs and `vm_insert_page`s new skb frag pages
into the same VA. So a cached registration would feed the GPU whatever arrived on
the first call, forever. You must therefore re-register per receive — paying 43%
of the win — and if anyone ever "optimizes" that away, the failure mode is silent
data corruption rather than an error. A live GUP pin also stops the kernel
recycling those frag pages, adding page-cache pressure.

Pinning is still worth 4.1× on D2H, so **pinned staging buffers are worth having
on their own**, independent of any networking.

## 2. The taxonomy that matters

"Zero-copy receive" names three different things, and only two of them can ever
work with a GPU:

| | Who owns the destination pages | Per-receive registration | Mechanisms |
|---|---|---|---|
| **A** | Kernel (driver page_pool); you get a remap or a token | **Fatal** — new physical pages each call | `TCP_ZEROCOPY_RECEIVE`, `splice()` from a socket, OpenOnload `onload_zc_recv` |
| **B** | You register a pool once; kernel picks the offset within it | Zero | **io_uring zcrx**, **devmem TCP**, AF_XDP UMEM, DPDK `rte_extmem_register` |
| **C** | You name the exact byte address per operation | Zero | **RDMA** (`ibv_reg_mr` + `ibv_post_recv` / RDMA_WRITE) |

Category A is what `TCP_ZEROCOPY_RECEIVE` is, and §1 is why it cannot be used.

**Category B has a cost that is routinely underestimated:** you avoid the copy but
the NIC scatters payload into `rx_buf_len` (default 4 KB) chunks at kernel-chosen
offsets. A 1 MB message arrives as ~256 non-adjacent descriptors. You trade one
`memcpy` for a gather — batched `cudaMemcpyAsync` per chunk or a device-side
gather kernel. Budget for that before concluding it wins.

## 3. Why none of it is available on this machine

Verified, not assumed:

```
Supermicro SYS-740GP-TNRT, bare metal   (only the kernel *flavour* is -oracle)
Ubuntu 20.04.6 LTS, kernel 5.15.0-1055  (Focal HWE ceiling IS 5.15; no apt path to 6.x)
1 x NVIDIA A40, driver 560.35.03 (proprietary, not the open modules)
  GPU_DIRECT_RDMA_SUPPORTED = 1, BAR1 = 65536 MiB (Above-4G/rBAR enabled)
  DMA_BUF_SUPPORTED = 0  <-- dmabuf export NOT available on this host
no /sys/class/infiniband, no nvidia_peermem, no ib_core, no rdma modules
NICs: eno1 down | eno2 UP at 1000 Mb/s | ens9f0 down | ens9f1 down
default route via eno2 -- the only live link
```

| mechanism | minimum kernel | blocked here by |
|---|---|---|
| `MSG_ZEROCOPY` (send only) | 4.14 TCP / 5.0 UDP | available, but send-side only and a documented loss below ~10 GbE |
| `TCP_ZEROCOPY_RECEIVE` | 4.18 | category A — unusable with CUDA (§1) |
| `IORING_OP_SEND_ZC` | 6.0 | kernel |
| **io_uring zcrx** | **6.15** | kernel **and** NIC |
| **devmem TCP** (RX) | **6.12** (TX 6.16) | kernel **and** NIC |
| AF_XDP zero-copy | 4.18+ per driver | no TCP stack; ZC-capable ports are the uncabled ones |
| GPUDirect RDMA / RoCE | n/a | **no RDMA hardware at all** |

Two independent blockers, and this is the important part: **upgrading the kernel
would not unlock devmem TCP or zcrx on this hardware.** Both require NIC
header-data split plus flow steering plus the netdev queue API. `i40e` (XL710) and
`ixgbe`/`X550T` do not provide it.

**Correction: the GPU side is not ready either.** This note previously claimed
`DMA_BUF_SUPPORTED = 1`. That reading used the wrong enum ordinal — attribute 122
is `GPU_DIRECT_RDMA_SUPPORTED`, which is indeed 1. The ground-truth test is the
export call itself, and it fails:

```
cuMemGetHandleForAddressRange(ptr, size, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD)
    -> CUDA_ERROR_NOT_SUPPORTED        (DMA_BUF_SUPPORTED = 0)
```

`nv_dma_buf_export` *is* present in the loaded `nvidia.ko`, so this is a platform
gate rather than a driver-build gate. `/boot/config-5.15.0-1055-oracle` has
`CONFIG_DMA_SHARED_BUFFER=y` but **`CONFIG_PCI_P2PDMA` and
`CONFIG_DMABUF_MOVE_NOTIFY` are both unset**. Rebuilding the kernel with those is
the *hypothesis* to test elsewhere, not a guaranteed fix.

Note also `GPU_DIRECT_RDMA_WRITES_ORDERING = 0` (`_NONE`): inbound peer writes are
not ordered against CUDA work, so any future GDR path must call
`cuFlushGPUDirectRDMAWrites(...)` on the host before a kernel may read
RDMA-landed data. Skipping that is a classic silent-corruption bug.

## 4. The argument that closes it even with perfect hardware

Wire time for one 4.36 MB continuation:

| link | wire time |
|---|---|
| 1 GbE (the only live link) | **34.87 ms** |
| 10 GbE | 3.49 ms |
| 25 GbE | 1.39 ms |
| 40 GbE (the uncabled ports) | 0.87 ms |
| **pinned D2H + H2D combined** | **0.37 ms** |

**At every plausible link speed, wire time exceeds the copy time being
optimized.** Zero-copy saves CPU cycles, not wire time, and with 72 mostly-idle
cores performing one `memcpy` per boundary, CPU is not the scarce resource. On the
actual link, one boundary's state needs 34.87 ms of wire against a 123.6 ms budget
— the network becomes the constraint long before copies do.

## 5. What to test in a better environment

If this is ever run somewhere with real interconnect, these are the experiments
worth doing, in descending order of expected value. Each needs a frozen protocol
before it is run.

**T1 — devmem TCP straight into GPU memory.** The only mechanism that removes
*both* the kernel copy and the H2D transfer. Export device memory as a dmabuf
(`cuMemGetHandleForAddressRange(..., CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, ...)` —
gate on `DMA_BUF_SUPPORTED`, which is **0** here), bind it to an RX queue via the `netdev` genl
`NETDEV_CMD_BIND_RX`, steer the 5-tuple with ethtool ntuple, and
`recvmsg(MSG_SOCK_DEVMEM)` reading `SCM_DEVMEM_DMABUF` tokens.
*Requires:* kernel ≥ 6.12, NIC with header-data split and flow steering (`gve`,
`bnxt_en`; check mlx5 status against the tree you run), open GPU kernel modules,
P2P-viable topology, attention to ACS/IOMMU.
*Measure:* end-to-end boundary latency against the pinned-host baseline, and the
gather cost for scattered 4 KB fragments.

**T2 — io_uring `IORING_OP_RECV` with a *fixed* buffer. Test this before zcrx.**
This is deliberately **not** zero-copy: the kernel still `memcpy`s. But it copies
**once, directly into your pre-registered `cudaHostAlloc` buffer**, with
registration done once at startup and none per receive. Against zcrx's forced
scatter-and-reassemble, one clean copy into the right buffer is very plausibly
faster. It is also far simpler and needs no NIC features.
*Requires:* io_uring (present even on 5.15). **This one is testable here today**
if a network path is ever introduced.

**T3 — io_uring zcrx.** True category B. Register an anonymous mapping,
`cudaHostRegister` it once, then `IORING_REGISTER_ZCRX_IFQ`. Headers still go
through the kernel TCP stack, so this is not bypass — `ss` and `tcpdump` still
work.
*Requires:* kernel ≥ 6.15, NIC memory-provider + HDS support, `ethtool -G <dev>
tcp-data-split on`, ntuple steering, RSS configured to steer other flows away.
*Compare against T2 explicitly*; do not assume it wins.

**T4 — RDMA / RoCEv2.** Only byte-exact option; mature. Register once with
`ibv_reg_mr`, or `ibv_reg_dmabuf_mr` for device memory (~kernel 5.12 +
rdma-core v34/35). *Deciding constraint:* it is not TCP — RoCEv2 is UDP/4791 — so
it is off the table if the peer must speak ordinary sockets.

**T0 — the precondition for all of the above.** None of this is worth running
until a distributed deployment exists *and* the transfer is on the critical path
rather than inside idle. Today the entire measured path is one process on one
GPU: there is no network transfer to optimize.

## 6. Do not

- **DPDK on this machine.** Binding `eno2` to `vfio-pci` removes the only default
  route and the host goes dark. Also requires hugepages (`HugePages_Total: 0`).
- **Kernel upgrade for this purpose.** It cannot unlock devmem TCP or zcrx on
  `i40e`/`ixgbe`. It would also force an NVIDIA DKMS rebuild and revalidation of
  every sealed artifact in this repository.
- **Jumbo frames.** `TCP_ZEROCOPY_RECEIVE` needs ~4168 MTU to page-align payload;
  that requires end-to-end agreement on a campus network this project does not
  administer. At the standard 1500 MTU the payload is 1448 bytes and can never
  fill a page, so it falls back essentially always.
- **Acquire RDMA hardware** for a 4.36 MB payload that already moves in 0.19 ms.

## 7. Repository liability found while investigating

`djinn/wire/transport/dpdk_transport.py` advertises `Performance: ~100 Gbps
(zero-copy)` and loads `ctypes.CDLL('./libgenie_transport.so')`. **That shared
object does not exist anywhere on this filesystem.** A reviewer opening that file
finds a performance claim backed by nothing. It should be deleted or explicitly
marked non-functional; it is tracked separately from this note.
