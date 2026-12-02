from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from craftground.environment.observation_converter import (
    METAL_RGBA_HANDLE_PREFIX,
    ObservationConverter,
    ObservationTensorType,
)
from craftground.proto.observation_space_pb2 import ObservationSpaceMessage
from craftground.screen_encoding_modes import ScreenEncodingMode


@pytest.mark.parametrize(
    "tensor_type,channels",
    [(ObservationTensorType.APPLE_TENSOR, [2, 1, 0]),
     (ObservationTensorType.CUDA_DLPACK, [0, 1, 2])],
)
def test_render_uses_processed_zero_copy_observation(tensor_type, channels):
    torch = pytest.importorskip("torch")
    converter = ObservationConverter(
        ScreenEncodingMode.ZEROCOPY_TORCH, 2, 2, MagicMock(), render_mode="rgb_array"
    )
    backing = torch.arange(16, dtype=torch.uint8).reshape(2, 2, 4)

    def import_frame(_):
        converter.internal_type = tensor_type
        converter._shared_frame = backing

    observation = ObservationSpaceMessage()
    with patch.object(converter, "initialize_zerocopy", side_effect=import_frame) as attach:
        first, _ = converter.convert(observation)
        expected = backing.flip(0)[..., channels].numpy()
        np.testing.assert_array_equal(converter.render(), expected)

        backing.add_(16)
        second, _ = converter.convert(observation)
        np.testing.assert_array_equal(converter.render(), expected + 16)
        np.testing.assert_array_equal(first.numpy(), expected)
        np.testing.assert_array_equal(second.numpy(), expected + 16)
        attach.assert_called_once()

    converter.release_shared_frame()
    assert converter.render() is None


def test_cuda_ipc_frame_records_read_completion():
    torch = pytest.importorskip("torch")
    converter = ObservationConverter(
        ScreenEncodingMode.ZEROCOPY_TORCH, 2, 2, MagicMock()
    )
    backing = torch.arange(16, dtype=torch.uint8).reshape(2, 2, 4)
    expected = backing[:, :, :3].flip(0)
    capsule, stream, event = object(), object(), MagicMock()
    handle = bytes(68)
    with (
        patch(
            "craftground.craftground_native.mtl_tensor_from_cuda_mem_handle",
            return_value=capsule,
        ),
        patch.object(torch.utils.dlpack, "from_dlpack", return_value=backing),
        patch.object(torch.cuda, "Event", return_value=event),
        patch.object(torch.cuda, "current_stream", return_value=stream) as current_stream,
    ):
        frame, _ = converter.convert(ObservationSpaceMessage(ipc_handle=handle))

    torch.testing.assert_close(frame, expected)
    current_stream.assert_called_once_with(frame.device)
    event.record.assert_called_once_with(stream)
    converter.finish_shared_frame_read()
    event.synchronize.assert_called_once()
    converter.release_shared_frame()
    assert event.synchronize.call_count == 2


@pytest.mark.parametrize(
    "prefix,channels",
    [(b"", [2, 1, 0]), (METAL_RGBA_HANDLE_PREFIX, [0, 1, 2])],
)
def test_metal_layout_and_read_completion(prefix, channels):
    torch = pytest.importorskip("torch")
    converter = ObservationConverter(
        ScreenEncodingMode.ZEROCOPY_TORCH, 3, 2, MagicMock()
    )
    backing = torch.arange(32, dtype=torch.uint8).reshape(2, 4, 4)[:, :3, :]
    expected = backing.flip(0)[..., channels]
    event = MagicMock()
    receiver = MagicMock()
    receiver.name = 42
    capsule = object()
    receiver.open.return_value = capsule
    converter.surface_receiver = receiver
    message = ObservationSpaceMessage(ipc_handle=prefix + (42).to_bytes(4, "little"))

    with (
        patch(f"{ObservationConverter.__module__}.imports_metal_dlpack", return_value=True),
        patch.object(torch.mps, "Event", return_value=event),
        patch.object(torch.utils.dlpack, "from_dlpack", return_value=backing) as from_dlpack,
    ):
        frame, _ = converter.convert(message)
        converter.finish_shared_frame_read()
        backing.fill_(0)
        converter.release_shared_frame()

    receiver.open.assert_called_once_with(3, 2)
    from_dlpack.assert_called_once_with(capsule)
    event.record.assert_called_once_with()
    assert event.synchronize.call_count == 2
    assert frame.is_contiguous()
    torch.testing.assert_close(frame, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "output_type",
    [ScreenEncodingMode.ZEROCOPY_TORCH, ScreenEncodingMode.ZEROCOPY_JAX],
)
def test_torch_without_mps_is_rejected_only_for_macos_zero_copy(
    output_type, monkeypatch
):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(
        "craftground.environment.observation_converter.sys.platform", "darwin"
    )
    monkeypatch.setattr(torch, "__version__", "1.13.1")

    with pytest.raises(
        RuntimeError, match=r"macOS zero-copy capture requires PyTorch >= 2\.0"
    ):
        ObservationConverter(output_type, 2, 2, MagicMock())

    for mode in (ScreenEncodingMode.RAW, ScreenEncodingMode.PNG):
        ObservationConverter(mode, 2, 2, MagicMock())


@pytest.mark.parametrize(
    "version, expected",
    [("2.0.1", False), ("2.8.0", False), ("2.9.0", True), ("2.9.0.dev20250801", True), ("2.15.0+cpu", True)],
)
def test_metal_dlpack_import_starts_with_torch_2_9(version, expected):
    from craftground.environment.observation_converter import imports_metal_dlpack

    assert imports_metal_dlpack(version) is expected
