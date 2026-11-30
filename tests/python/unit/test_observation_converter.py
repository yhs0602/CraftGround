from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from craftground.environment.observation_converter import (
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
    converter.finish_cuda_read()
    event.synchronize.assert_called_once()
    converter.release_shared_frame()
    assert event.synchronize.call_count == 2
