#include "ipc_cuda.h"
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#if defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <system_error>
#include <unistd.h>
#endif

namespace {
struct ImportedFrame {
    DLManagedTensor tensor{};
    int64_t shape[3];
    int64_t strides[3];
    cudaExternalMemory_t external_memory = nullptr;
};

void checkCuda(cudaError_t err, const char *operation) {
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(err)
        );
    }
}

void deleteDLManagedTensor(DLManagedTensor *tensor) {
    auto *frame = static_cast<ImportedFrame *>(tensor->manager_ctx);
    const int device = tensor->dl_tensor.device.device_id;
    int previous_device = -1;
    cudaGetDevice(&previous_device);
    cudaError_t err = cudaSetDevice(device);
    if (err == cudaSuccess) {
        if (frame->external_memory) {
            // Python waits for the stream event recorded after reading the
            // mapping.
            err = cudaFree(tensor->dl_tensor.data);
            cudaError_t destroy =
                cudaDestroyExternalMemory(frame->external_memory);
            if (err == cudaSuccess)
                err = destroy;
        } else {
            // A consumer may still be copying the final frame on another
            // stream.
            cudaDeviceSynchronize();
            err = cudaIpcCloseMemHandle(tensor->dl_tensor.data);
        }
    }
    if (err != cudaSuccess) {
        fprintf(
            stderr,
            "Failed to release shared CUDA frame: %s\n",
            cudaGetErrorString(err)
        );
    }
    if (previous_device >= 0 && previous_device != device) {
        cudaSetDevice(previous_device);
    }
    delete frame;
}
std::unique_ptr<ImportedFrame> makeFrame(int width, int height, int device) {
    auto frame = std::make_unique<ImportedFrame>();
    frame->shape[0] = height;
    frame->shape[1] = width;
    frame->shape[2] = 4;
    frame->strides[0] = static_cast<int64_t>(width) * 4;
    frame->strides[1] = 4;
    frame->strides[2] = 1;
    DLManagedTensor *tensor = &frame->tensor;
    tensor->dl_tensor.ndim = 3;
    tensor->dl_tensor.shape = frame->shape;
    tensor->dl_tensor.strides = frame->strides;
    tensor->dl_tensor.dtype = DLDataType{kDLUInt, 8, 1};
    tensor->dl_tensor.device = DLDevice{kDLCUDA, device};
    tensor->manager_ctx = frame.get();
    tensor->deleter = deleteDLManagedTensor;

    return frame;
}
} // namespace

DLManagedTensor *mtl_tensor_from_cuda_ipc_handle(
    const std::string &cuda_ipc_handle, int width, int height
) {
    cudaIpcMemHandle_t handle;
    int device;
    if (cuda_ipc_handle.size() != sizeof(handle) + sizeof(device)) {
        throw std::invalid_argument("Invalid CUDA IPC handle size");
    }
    memcpy(&handle, cuda_ipc_handle.data(), sizeof(handle));
    memcpy(&device, cuda_ipc_handle.data() + sizeof(handle), sizeof(device));

    auto frame = makeFrame(width, height, device);
    DLManagedTensor *tensor = &frame->tensor;
    checkCuda(cudaSetDevice(device), "Failed to select CUDA device");
    checkCuda(
        cudaIpcOpenMemHandle(
            &tensor->dl_tensor.data, handle, cudaIpcMemLazyEnablePeerAccess
        ),
        "Failed to open CUDA IPC handle"
    );
    cudaPointerAttributes attributes{};
    cudaError_t err =
        cudaPointerGetAttributes(&attributes, tensor->dl_tensor.data);
    if (err != cudaSuccess || !attributes.devicePointer ||
        attributes.device != device) {
        cudaIpcCloseMemHandle(tensor->dl_tensor.data);
        checkCuda(err, "Failed to get CUDA pointer attributes");
        throw std::runtime_error(
            "CUDA IPC pointer does not belong to the selected device"
        );
    }
    frame.release();
    return tensor;
}

#if defined(__linux__)
DLManagedTensor *cuda_tensor_from_vulkan_buffer(
    int fd,
    const std::string &uuid,
    uint64_t allocation_size,
    int width,
    int height
) {
    if (width <= 0 || height <= 0 || uuid.size() != sizeof(cudaUUID_t)) {
        throw std::invalid_argument(
            "Invalid Vulkan CUDA frame dimensions or device UUID"
        );
    }
    const uint64_t frame_size = static_cast<uint64_t>(width) * height * 4;
    if (allocation_size < frame_size) {
        throw std::invalid_argument(
            "Vulkan allocation is smaller than the CUDA frame"
        );
    }

    int device_count;
    checkCuda(
        cudaGetDeviceCount(&device_count), "Failed to enumerate CUDA devices"
    );
    int device = 0;
    for (; device < device_count; ++device) {
        cudaDeviceProp props{};
        checkCuda(
            cudaGetDeviceProperties(&props, device),
            "Failed to query CUDA device"
        );
        if (std::memcmp(&props.uuid, uuid.data(), uuid.size()) == 0)
            break;
    }
    if (device == device_count) {
        throw std::runtime_error(
            "Vulkan render GPU is not visible to Python CUDA"
        );
    }
    auto frame = makeFrame(width, height, device);
    struct RestoreDevice {
        int id;
        ~RestoreDevice() { cudaSetDevice(id); }
    };
    int previous_device;
    checkCuda(
        cudaGetDevice(&previous_device), "Failed to get current CUDA device"
    );
    RestoreDevice restore_device{previous_device};
    checkCuda(cudaSetDevice(device), "Failed to select Vulkan's CUDA device");

    // CUDA owns the duplicate after a successful import. Python owns the
    // received fd.
    const int import_fd = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (import_fd < 0) {
        throw std::system_error(
            errno, std::generic_category(), "Failed to duplicate Vulkan fd"
        );
    }
    cudaExternalMemoryHandleDesc handle{};
    handle.type = cudaExternalMemoryHandleTypeOpaqueFd;
    handle.handle.fd = import_fd;
    handle.size = allocation_size;
    handle.flags = cudaExternalMemoryDedicated;
    cudaError_t err =
        cudaImportExternalMemory(&frame->external_memory, &handle);
    if (err != cudaSuccess) {
        close(import_fd);
        checkCuda(err, "Failed to import Vulkan buffer into CUDA");
    }

    cudaExternalMemoryBufferDesc mapping{};
    mapping.size = frame_size;
    err = cudaExternalMemoryGetMappedBuffer(
        &frame->tensor.dl_tensor.data, frame->external_memory, &mapping
    );
    if (err != cudaSuccess) {
        cudaDestroyExternalMemory(frame->external_memory);
        checkCuda(err, "Failed to map Vulkan buffer into CUDA");
    }
    return &frame.release()->tensor;
}
#endif
