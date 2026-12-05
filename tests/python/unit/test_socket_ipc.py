import signal
import socket
import threading
from time import sleep
import pytest
from unittest.mock import MagicMock, patch
import struct

from craftground.buffered_socket import BufferedSocket
from craftground.csv_logger import CsvLogger
from craftground.environment.socket_ipc import SocketIPC
from craftground.proto.action_space_pb2 import ActionSpaceMessageV2
from craftground.proto.initial_environment_pb2 import HandshakeAck, InitialEnvironmentMessage
from craftground.protocol_version import CRAFTGROUND_PROTOCOL_VERSION
from craftground.proto.observation_space_pb2 import ObservationSpaceMessage


@pytest.fixture
def mock_logger():
    return MagicMock(spec=CsvLogger)


@pytest.fixture
def mock_initial_environment():
    return InitialEnvironmentMessage()


@pytest.fixture
def socket_ipc(mock_logger, mock_initial_environment):
    return SocketIPC(
        logger=mock_logger, initial_environment=mock_initial_environment, port=8000
    )


@patch("os.path.exists")
@patch("os.name", "posix")
def test_check_port_unix(mock_exists, socket_ipc):
    mock_exists.side_effect = lambda path: path == "/tmp/minecraftrl_8000.sock"

    socket_ipc.find_free_port = False
    with pytest.raises(FileExistsError):
        socket_ipc.check_port(8000)

    socket_ipc.find_free_port = True
    port = socket_ipc.check_port(8000)
    assert port > 8000


@patch("socket.socket")
def test_send_initial_environment(mock_socket, socket_ipc, mock_initial_environment):
    mock_sock = MagicMock()
    mock_socket.return_value = mock_sock
    socket_ipc.sock = mock_sock

    mock_initial_environment.seed = "42"
    socket_ipc._send_initial_environment(mock_initial_environment)

    payload = mock_initial_environment.SerializeToString()
    mock_sock.sendall.assert_called_once_with(struct.pack("<I", len(payload)) + payload)


@patch("socket.socket")
def test_send_action(mock_socket, socket_ipc):
    mock_sock = MagicMock()
    mock_socket.return_value = mock_sock
    socket_ipc.sock = mock_sock

    action = ActionSpaceMessageV2(forward=True)
    socket_ipc.send_action(action, ["command1", "command2"])

    mock_sock.sendall.assert_called_once()
    packet = mock_sock.sendall.call_args.args[0]
    assert struct.unpack("<I", packet[:4]) == (len(packet) - 4,)
    message = ActionSpaceMessageV2.FromString(packet[4:])
    assert message.forward
    assert list(message.commands) == ["command1", "command2"]


@patch("socket.socket")
def test_read_observation(mock_socket, socket_ipc):
    mock_sock = MagicMock()
    mock_socket.return_value = mock_sock
    socket_ipc.buffered_socket = MagicMock(spec=BufferedSocket)

    example_observation = ObservationSpaceMessage().SerializeToString()
    socket_ipc.buffered_socket.read.side_effect = [
        struct.pack("<I", len(example_observation)),
        example_observation,
    ]

    observation = socket_ipc.read_observation()

    assert isinstance(observation, ObservationSpaceMessage)


@patch("os.remove")
@patch("os.kill")
def test_remove_orphan_java_processes(mock_kill, mock_remove, socket_ipc):
    mock_remove.side_effect = lambda path: path == "/tmp/minecraftrl_8000.sock"
    with patch("psutil.process_iter") as mock_process_iter:
        mock_process = MagicMock()
        mock_process.open_files.return_value = [
            MagicMock(path="/tmp/minecraftrl_8000.sock")
        ]
        mock_process.info = {"name": "java", "pid": 1234}
        mock_process_iter.return_value = [mock_process]

        socket_ipc.remove_orphan_java_processes()

        mock_kill.assert_called_with(1234, signal.SIGTERM)


@patch("craftground.buffered_socket.socket.socket")
def test_start_communication(mock_socket, socket_ipc):
    mock_sock = MagicMock()
    mock_socket.return_value = mock_sock
    socket_ipc.sock = mock_sock
    ack = HandshakeAck(
        protocol_version=CRAFTGROUND_PROTOCOL_VERSION,
        minecraft_version="26.3",
        render_backend="opengl",
    ).SerializeToString()
    chunks = iter((struct.pack("<I", len(ack)), ack))

    def receive(target):
        chunk = next(chunks)
        target[:len(chunk)] = chunk
        return len(chunk)

    mock_sock.recv_into.side_effect = receive

    socket_ipc.start_communication(threading.Event())

    mock_sock.sendall.assert_called_once()


def test_silent_handshake_propagates_timeout(socket_ipc):
    socket_ipc.sock = MagicMock()
    socket_ipc.sock.gettimeout.return_value = 30
    socket_ipc.sock.recv_into.side_effect = [
        socket.timeout("silent peer"),
        AssertionError("handshake read retried after timeout"),
    ]
    socket_ipc.buffered_socket = BufferedSocket(socket_ipc.sock)
    with pytest.raises(socket.timeout, match="silent peer"):
        socket_ipc._read_handshake_ack()
    socket_ipc.sock.recv_into.assert_called_once()
    socket_ipc.sock.settimeout.assert_called_with(30)


def test_loopback_listener_ignores_unrelated_connections(mock_logger, mock_initial_environment):
    ipc = SocketIPC(mock_logger, mock_initial_environment, 0, listen_tcp=True)
    token = ipc.prepare_connection()
    endpoint = ("127.0.0.1", ipc.port)
    try:
        with socket.create_connection(endpoint, timeout=3) as probe:
            probe.sendall(b"GET / HTTP/1.0\r\nHost: localhost\r\n\r\n")
        with socket.create_connection(endpoint, timeout=3) as runtime:
            runtime.sendall(token.encode("ascii"))
            ipc._connect_server(threading.Event())
            assert ipc.sock.getpeername() == runtime.getsockname()
    finally:
        ipc.destroy(send_exit=False)


@patch("socket.socket")
def test_send_commands(mock_socket, socket_ipc):
    mock_sock = MagicMock()
    mock_socket.return_value = mock_sock
    socket_ipc.sock = mock_sock

    socket_ipc.send_commands(["command1", "command2"])

    mock_sock.sendall.assert_called_once()


@patch("socket.socket")
def test_send_fastreset2(mock_socket, socket_ipc):
    mock_sock = MagicMock()
    mock_socket.return_value = mock_sock
    socket_ipc.sock = mock_sock

    socket_ipc.send_fastreset2(["extra_command"])

    mock_sock.sendall.assert_called_once()


@patch("socket.socket")
def test_send_respawn2(mock_socket, socket_ipc):
    mock_sock = MagicMock()
    mock_socket.return_value = mock_sock
    socket_ipc.sock = mock_sock

    socket_ipc.send_respawn2()

    mock_sock.sendall.assert_called_once()


@patch("socket.socket")
def test_send_exit(mock_socket, socket_ipc):
    mock_sock = MagicMock()
    mock_socket.return_value = mock_sock
    socket_ipc.sock = mock_sock

    socket_ipc.send_exit()

    mock_sock.sendall.assert_called_once()


@patch("socket.socket")
def test_connect_server(mock_socket, socket_ipc):
    mock_sock = MagicMock()
    mock_socket.return_value = mock_sock
    event = threading.Event()
    socket_ipc._connect_server(event)

    sleep(5)
    event.set()

    assert socket_ipc.sock is not None


def test_large_observation_survives_fragmented_reads_and_timeout(socket_ipc):
    depth = [1.0, 0.125, 0.5, 0.0] * (1920 * 1080 // 4)
    payload = ObservationSpaceMessage(depth=depth).SerializeToString()
    next_payload = ObservationSpaceMessage(yaw=30).SerializeToString()
    stream = memoryview(
        struct.pack("<I", len(payload)) + payload
        + struct.pack("<I", len(next_payload)) + next_payload
    )
    offset = 0
    timed_out = False

    def receive(target):
        nonlocal offset, timed_out
        if offset > 4 and not timed_out:
            timed_out = True
            raise socket.timeout
        count = min(len(target), len(stream) - offset, 8191)
        target[:count] = stream[offset:offset + count]
        offset += count
        return count

    socket_ipc.sock = MagicMock()
    socket_ipc.sock.recv_into.side_effect = receive
    reader = socket_ipc.buffered_socket = BufferedSocket(socket_ipc.sock)

    assert socket_ipc.read_observation().SerializeToString() == payload
    assert socket_ipc.read_observation().SerializeToString() == next_payload
    assert timed_out
    assert reader.read(4) == b""
