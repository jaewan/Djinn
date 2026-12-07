/* Managed-memory (UVM) allocator for torch.cuda.memory.CUDAPluggableAllocator.
 *
 * alloc -> cuMemAllocManaged(CU_MEM_ATTACH_GLOBAL), free -> cuMemFree.
 * Uses the DRIVER API (libcuda.so.1) so it does not load a second CUDA
 * runtime next to torch's bundled one; allocations go to the context that is
 * current on the calling thread (torch's primary context), or the device's
 * primary context if none is current.
 * Env UVM_SHIM_PREFER_GPU=1 adds cuMemAdvise(PREFERRED_LOCATION=device) and
 * (ACCESSED_BY=device) per allocation. Counters: uvm_shim_bytes_in_use,
 * uvm_shim_peak_bytes, uvm_shim_reset_peak, uvm_shim_failures.
 * The allocator does no caching: every tensor is a driver call.
 */
#include <cuda.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct CUstream_st *cudaStream_t_shim;

static atomic_size_t in_use = 0, peak = 0, failures = 0;
static int prefer_gpu = -1;

static void ensure_ctx(int device) {
    CUcontext cur = NULL;
    if (cuCtxGetCurrent(&cur) == CUDA_SUCCESS && cur != NULL) return;
    CUdevice dev;
    CUcontext ctx;
    cuInit(0);
    if (cuDeviceGet(&dev, device) == CUDA_SUCCESS && cuDevicePrimaryCtxRetain(&ctx, dev) == CUDA_SUCCESS)
        cuCtxSetCurrent(ctx);
}

void *uvm_alloc(size_t size, int device, cudaStream_t_shim stream) {
    (void)stream;
    if (size == 0) size = 1;
    ensure_ctx(device);
    CUdeviceptr ptr = 0;
    CUresult r = cuMemAllocManaged(&ptr, size, CU_MEM_ATTACH_GLOBAL);
    if (r != CUDA_SUCCESS) {
        atomic_fetch_add(&failures, 1);
        return NULL; /* torch raises OutOfMemoryError on NULL */
    }
    if (prefer_gpu < 0) {
        const char *e = getenv("UVM_SHIM_PREFER_GPU");
        prefer_gpu = (e && e[0] == '1') ? 1 : 0;
    }
    if (prefer_gpu) {
        CUdevice dev;
        cuDeviceGet(&dev, device);
        cuMemAdvise(ptr, size, CU_MEM_ADVISE_SET_PREFERRED_LOCATION, dev);
        cuMemAdvise(ptr, size, CU_MEM_ADVISE_SET_ACCESSED_BY, dev);
    }
    size_t now = atomic_fetch_add(&in_use, size) + size;
    size_t p = atomic_load(&peak);
    while (now > p && !atomic_compare_exchange_weak(&peak, &p, now)) {}
    return (void *)ptr;
}

void uvm_free(void *ptr, size_t size, int device, cudaStream_t_shim stream) {
    (void)device;
    (void)stream;
    if (ptr == NULL) return;
    if (size == 0) size = 1;
    cuMemFree((CUdeviceptr)ptr);
    atomic_fetch_sub(&in_use, size);
}

size_t uvm_shim_bytes_in_use(void) { return atomic_load(&in_use); }
size_t uvm_shim_peak_bytes(void) { return atomic_load(&peak); }
void uvm_shim_reset_peak(void) { atomic_store(&peak, atomic_load(&in_use)); }
size_t uvm_shim_failures(void) { return atomic_load(&failures); }
