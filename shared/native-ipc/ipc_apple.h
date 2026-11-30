#ifndef __IPC_APPLE_H__
#define __IPC_APPLE_H__

void register_iosurface_receiver(py::module_ &module);

py::object
mtl_tensor_from_mach_port(unsigned int machPort, int width, int height);

#endif // __IPC_APPLE_H__