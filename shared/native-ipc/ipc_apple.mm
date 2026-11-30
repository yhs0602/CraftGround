#include <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
#include "ipc_apple.h"
#include "ipc_dlpack.h"
#include "iosurface_message.h"
#include <stdexcept>
#include <string>

IOSurfaceRef getIOSurfaceFromMachPort(mach_port_t machPort) {
    mach_port_type_t portType;
    kern_return_t result =
        mach_port_type(mach_task_self(), machPort, &portType);
    if (result != KERN_SUCCESS) {
        std::string error_msg = "Failed to query Mach Port type: ";
        error_msg += mach_error_string(result);
        throw std::runtime_error(error_msg);
    }
    if (!(portType & MACH_PORT_TYPE_SEND)) {
        std::string error_msg = "Mach Port does not have SEND rights. Type: 0x";
        error_msg += std::to_string(portType);
        throw std::runtime_error(error_msg);
    }

    IOSurfaceRef ioSurface = IOSurfaceLookupFromMachPort(machPort);
    return ioSurface;
}

namespace {
struct MetalDLPackTensor {
    MetalDLPackTensor(id<MTLBuffer> buffer, int width, int height, size_t pitch)
        : buffer(buffer), shape{height, width, 4},
          strides{static_cast<int64_t>(pitch), 4, 1} {
        tensor.dl_tensor.data = (__bridge void *)buffer;
        tensor.dl_tensor.device = {kDLMetal, 0};
        tensor.dl_tensor.ndim = 3;
        tensor.dl_tensor.dtype = {kDLUInt, 8, 1};
        tensor.dl_tensor.shape = shape;
        tensor.dl_tensor.strides = strides;
        tensor.manager_ctx = this;
        tensor.deleter = [](DLManagedTensor *managed) {
            delete static_cast<MetalDLPackTensor *>(managed->manager_ctx);
        };
    }

    // The buffer's deallocator owns the IOSurface reference.
    id<MTLBuffer> buffer;
    int64_t shape[3];
    int64_t strides[3];
    DLManagedTensor tensor{};
};
} // namespace

py::object
mtl_tensor_from_mach_port(unsigned int machPort, int width, int height) {
    IOSurfaceRef ioSurface = getIOSurfaceFromMachPort((mach_port_t)machPort);
    if (!ioSurface) {
        throw std::runtime_error("Failed to initialize IOSurface");
    }

    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
        CFRelease(ioSurface);
        throw std::runtime_error("Failed to create Metal device");
    }

    size_t bytesPerRow = IOSurfaceGetBytesPerRow(ioSurface);
    if (width <= 0 || height <= 0 ||
        IOSurfaceGetWidth(ioSurface) != static_cast<size_t>(width) ||
        IOSurfaceGetHeight(ioSurface) != static_cast<size_t>(height) ||
        IOSurfaceGetBytesPerElement(ioSurface) != 4 ||
        bytesPerRow < static_cast<size_t>(width) * 4 ||
        bytesPerRow > IOSurfaceGetAllocSize(ioSurface) / height) {
        CFRelease(ioSurface);
        throw std::runtime_error(
            "IOSurface layout does not match the observation"
        );
    }
    size_t length = bytesPerRow * height;

    id<MTLBuffer> mtlBuffer = [device
        newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(ioSurface)
                          length:length
                         options:MTLResourceStorageModeShared
                     deallocator:^(void *_Nonnull pointer, NSUInteger length) {
                       CFRelease(ioSurface);
                     }];

    if (!mtlBuffer) {
        CFRelease(ioSurface);
        throw std::runtime_error(
            "Failed to create Metal buffer from IOSurface"
        );
    }

    auto *tensor = new MetalDLPackTensor(mtlBuffer, width, height, bytesPerRow);
    return to_dlpack_capsule(&tensor->tensor);
}

namespace {
class IOSurfaceReceiver {
  public:
    IOSurfaceReceiver() {
        auto result = mach_port_allocate(
            mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &name
        );
        if (result != KERN_SUCCESS)
            throw std::runtime_error(mach_error_string(result));
    }
    IOSurfaceReceiver(const IOSurfaceReceiver &) = delete;
    ~IOSurfaceReceiver() { mach_port_destroy(mach_task_self(), name); }

    py::object open(int width, int height) {
        struct {
            IOSurfaceMessage message;
            mach_msg_trailer_t trailer;
        } buffer{};
        auto &message = buffer.message;
        auto result = mach_msg(
            &message.header,
            MACH_RCV_MSG | MACH_RCV_TIMEOUT,
            0,
            sizeof(buffer),
            name,
            0,
            MACH_PORT_NULL
        );
        if (result != MACH_MSG_SUCCESS)
            throw std::runtime_error(mach_error_string(result));
        if (message.header.msgh_id != IOSurfaceMessageId ||
            !(message.header.msgh_bits & MACH_MSGH_BITS_COMPLEX) ||
            message.header.msgh_size != sizeof(message) ||
            message.body.msgh_descriptor_count != 1 ||
            message.surface.type != MACH_MSG_PORT_DESCRIPTOR ||
            message.surface.disposition != MACH_MSG_TYPE_PORT_SEND) {
            mach_msg_destroy(&message.header);
            throw std::runtime_error("Invalid IOSurface message");
        }
        try {
            auto tensor =
                mtl_tensor_from_mach_port(message.surface.name, width, height);
            mach_port_deallocate(mach_task_self(), message.surface.name);
            return tensor;
        } catch (...) {
            mach_port_deallocate(mach_task_self(), message.surface.name);
            throw;
        }
    }
    mach_port_name_t name;
};
} // namespace

void register_iosurface_receiver(py::module_ &module) {
    py::class_<IOSurfaceReceiver>(module, "IOSurfaceReceiver")
        .def(py::init<>())
        .def_readonly("name", &IOSurfaceReceiver::name)
        .def("open", &IOSurfaceReceiver::open);
}
