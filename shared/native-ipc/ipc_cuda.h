#ifndef __IPC_CUDA_H__
#define __IPC_CUDA_H__

#include "dlpack.h"
#include <cuda_runtime.h>
#include <string>
DLManagedTensor *mtl_tensor_from_cuda_ipc_handle(
    const std::string &cuda_ipc_handle, int width, int height
);

#if defined(__linux__)
DLManagedTensor *cuda_tensor_from_vulkan_buffer(
    int fd,
    const std::string &uuid,
    uint64_t allocation_size,
    int width,
    int height
);
#endif

#endif // __IPC_CUDA_H__