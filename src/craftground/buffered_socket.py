import socket
import time


class BufferedSocket:
    def __init__(self, sock: socket.socket):
        self.socket = sock
        self.buffer = b""

    def read(self, n: int, wait=False) -> bytes:
        if n <= len(self.buffer):
            result, self.buffer = self.buffer[:n], self.buffer[n:]
            return result

        # Large observations arrive in many fragments. Fill one buffer instead
        # of copying the accumulated prefix for every fragment.
        data = memoryview(bytearray(n))
        offset = len(self.buffer)
        data[:offset] = self.buffer
        while offset < n:
            try:
                received = self.socket.recv_into(data[offset:])
            except socket.timeout:
                if not wait:
                    raise
                time.sleep(0.01)
                continue
            if not received:
                break
            offset += received

        self.buffer = b""
        return bytes(data[:offset])
