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
        throw std::runtime_error("Failed to create Metal buffer from IOSurface"
        );
    }

    auto *tensor = new MetalDLPackTensor(mtlBuffer, width, height, bytesPerRow);
    return to_dlpack_capsule(&tensor->tensor);
}

static DLTensor &unconsumed_metal_tensor(py::capsule &capsule) {
    if (std::string(capsule.name() ? capsule.name() : "") != "dltensor") {
        throw std::runtime_error("Metal frame capsule was already consumed");
    }
    auto *managed = capsule.get_pointer<DLManagedTensor>();
    if (!managed || managed->dl_tensor.device.device_type != kDLMetal ||
        managed->dl_tensor.ndim != 3 || !managed->dl_tensor.strides) {
        throw std::runtime_error("Expected a Metal DLPack frame capsule");
    }
    return managed->dl_tensor;
}

int64_t metal_frame_row_pitch(py::capsule capsule) {
    return unconsumed_metal_tensor(capsule).strides[0];
}

void copy_metal_frame_to_buffer(
    py::capsule capsule, uintptr_t destination, size_t nbytes
) {
    id<MTLBuffer> source =
        (__bridge id<MTLBuffer>)unconsumed_metal_tensor(capsule).data;
    // PyTorch MPS storage pointers are id<MTLBuffer> handles. PyTorch 2.9
    // exports the same pointer as kDLMetal DLPack data.
    id object = (__bridge id) reinterpret_cast<void *>(destination);
    if (!object || ![object conformsToProtocol:@protocol(MTLBuffer)]) {
        throw std::runtime_error("Destination is not a Metal buffer");
    }
    id<MTLBuffer> target = (id<MTLBuffer>)object;
    if (target.device != source.device) {
        throw std::runtime_error("Source and destination use different GPUs");
    }
    if (nbytes == 0 || source.length < nbytes || target.length < nbytes) {
        throw std::runtime_error("Metal frame copy exceeds a buffer length");
    }

    static id<MTLDevice> queueDevice = nil;
    static id<MTLCommandQueue> queue = nil;
    if (queueDevice != source.device) {
        queue = [source.device newCommandQueue];
        queueDevice = source.device;
    }
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
    [blit copyFromBuffer:source
             sourceOffset:0
                 toBuffer:target
        destinationOffset:0
                     size:nbytes];
    [blit endEncoding];
    [commands commit];
    {
        py::gil_scoped_release release;
        [commands waitUntilCompleted];
    }
    if (commands.status != MTLCommandBufferStatusCompleted) {
        throw std::runtime_error("Metal frame copy failed");
    }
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
