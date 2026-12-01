#ifndef __IPC_APPLE_H__
#define __IPC_APPLE_H__

void register_iosurface_receiver(py::module_ &module);

py::object
mtl_tensor_from_mach_port(unsigned int machPort, int width, int height);

int64_t metal_frame_row_pitch(py::capsule capsule);

// Blits a Metal DLPack frame into a caller-owned MTLBuffer and waits for it.
void copy_metal_frame_to_buffer(
    py::capsule capsule, uintptr_t destination, size_t nbytes
);

#endif // __IPC_APPLE_H__