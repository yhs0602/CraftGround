import array
import os
import socket
import struct
from tempfile import TemporaryDirectory

# The observation carries a version marker. The fd and metadata travel in a
# separate datagram so the frame works with both observation transports.
DIRECT_BUFFER_HANDLE = b"VKFD\x01"
FD_SOCKET_ENV = "CRAFTGROUND_VULKAN_CUDA_FD_SOCKET"
_METADATA = struct.Struct("<16sQ")


class VulkanCudaImportError(RuntimeError):
    """The descriptor for a direct Vulkan capture could not be imported."""


class VulkanCudaBufferReceiver:
    def __init__(self) -> None:
        self._directory = TemporaryDirectory(prefix="craftground-vk-", dir="/tmp")
        self.path = os.path.join(self._directory.name, "buffer")
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            self._socket.bind(self.path)
            self._socket.setblocking(False)
        except BaseException:
            self.close()
            raise

    def open(self, width: int, height: int):
        from ..craftground_native import cuda_tensor_from_vulkan_buffer

        fds = array.array("i")
        try:
            # The renderer sends the descriptor before publishing the first observation.
            data, ancillary, flags, _ = self._socket.recvmsg(
                _METADATA.size,
                socket.CMSG_SPACE(fds.itemsize),
                socket.MSG_CMSG_CLOEXEC,
            )
            for level, kind, payload in ancillary:
                if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                    fds.frombytes(payload[: len(payload) - len(payload) % fds.itemsize])
            if (
                flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC)
                or len(fds) != 1
                or len(data) != _METADATA.size
            ):
                raise RuntimeError("Invalid Vulkan CUDA buffer descriptor")
            uuid, size = _METADATA.unpack(data)
            return cuda_tensor_from_vulkan_buffer(fds[0], uuid, size, width, height)
        finally:
            for fd in fds:
                os.close(fd)
            self.close()

    def close(self) -> None:
        self._socket.close()
        self._directory.cleanup()
