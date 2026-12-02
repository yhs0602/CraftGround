"""Imports a synthetic IOSurface through both macOS Torch frame paths."""

import ctypes
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")

WIDTH, HEIGHT, PITCH = 61, 5, 256


def _create_surface():
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    io = ctypes.CDLL("/System/Library/Frameworks/IOSurface.framework/IOSurface")
    vp = ctypes.c_void_p
    cf.CFDictionaryCreateMutable.restype = vp
    cf.CFDictionaryCreateMutable.argtypes = [vp, ctypes.c_long, vp, vp]
    cf.CFNumberCreate.restype = vp
    cf.CFNumberCreate.argtypes = [vp, ctypes.c_long, vp]
    cf.CFDictionarySetValue.argtypes = [vp, vp, vp]
    cf.CFRelease.argtypes = [vp]
    io.IOSurfaceCreate.restype = vp
    io.IOSurfaceCreate.argtypes = [vp]
    io.IOSurfaceGetBaseAddress.restype = vp
    io.IOSurfaceGetBaseAddress.argtypes = [vp]
    io.IOSurfaceGetBytesPerRow.restype = ctypes.c_size_t
    io.IOSurfaceGetBytesPerRow.argtypes = [vp]
    io.IOSurfaceLock.argtypes = [vp, ctypes.c_uint32, vp]
    io.IOSurfaceUnlock.argtypes = [vp, ctypes.c_uint32, vp]
    io.IOSurfaceCreateMachPort.restype = ctypes.c_uint32
    io.IOSurfaceCreateMachPort.argtypes = [vp]

    properties = cf.CFDictionaryCreateMutable(
        None,
        0,
        ctypes.addressof(ctypes.c_char.in_dll(cf, "kCFTypeDictionaryKeyCallBacks")),
        ctypes.addressof(ctypes.c_char.in_dll(cf, "kCFTypeDictionaryValueCallBacks")),
    )
    for key, value in (
        ("kIOSurfaceWidth", WIDTH),
        ("kIOSurfaceHeight", HEIGHT),
        ("kIOSurfaceBytesPerElement", 4),
        ("kIOSurfaceBytesPerRow", PITCH),
        ("kIOSurfacePixelFormat", 0x52474241),  # 'RGBA'
    ):
        number = cf.CFNumberCreate(None, 3, ctypes.byref(ctypes.c_int32(value)))
        cf.CFDictionarySetValue(properties, vp.in_dll(io, key), number)
        cf.CFRelease(number)
    surface = io.IOSurfaceCreate(properties)
    cf.CFRelease(properties)
    assert surface and io.IOSurfaceGetBytesPerRow(surface) == PITCH

    def write(pixels: np.ndarray) -> None:
        padded = np.zeros((HEIGHT, PITCH), dtype=np.uint8)
        padded[:, : WIDTH * 4] = pixels.reshape(HEIGHT, WIDTH * 4)
        io.IOSurfaceLock(surface, 0, None)
        ctypes.memmove(io.IOSurfaceGetBaseAddress(surface), padded.ctypes.data, padded.nbytes)
        io.IOSurfaceUnlock(surface, 0, None)

    return io.IOSurfaceCreateMachPort(surface), write


@pytest.mark.parametrize("dlpack", [True, False], ids=["dlpack", "metal-blit"])
def test_retained_rgb_frames(dlpack):
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("MPS is unavailable")
    from craftground.environment import observation_converter as module
    from craftground.proto.observation_space_pb2 import ObservationSpaceMessage
    from craftground.screen_encoding_modes import ScreenEncodingMode

    if dlpack and not module.imports_metal_dlpack(torch.__version__):
        pytest.skip("PyTorch < 2.9 cannot import Metal DLPack")

    port, write = _create_surface()
    rng = np.random.default_rng(0)
    first = rng.integers(0, 256, (HEIGHT, WIDTH, 4), dtype=np.uint8)
    second = rng.integers(0, 256, (HEIGHT, WIDTH, 4), dtype=np.uint8)
    converter = module.ObservationConverter(
        ScreenEncodingMode.ZEROCOPY_TORCH, WIDTH, HEIGHT, MagicMock()
    )
    message = ObservationSpaceMessage(
        ipc_handle=module.METAL_RGBA_HANDLE_PREFIX + port.to_bytes(4, "little")
    )

    with patch.object(module, "imports_metal_dlpack", return_value=dlpack):
        write(first)
        frame_1, _ = converter.convert(message)
        converter.finish_shared_frame_read()
        write(second)
        frame_2, _ = converter.convert(message)
        converter.release_shared_frame()

    assert frame_1.device.type == "mps" and frame_1.is_contiguous()
    np.testing.assert_array_equal(frame_1.cpu().numpy(), first[::-1, :, :3])
    np.testing.assert_array_equal(frame_2.cpu().numpy(), second[::-1, :, :3])
