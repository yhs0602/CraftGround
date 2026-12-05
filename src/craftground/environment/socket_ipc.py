import os
import secrets
import signal
import struct
import threading
import time
from typing import Dict, List, Optional, Union

import psutil
from craftground.buffered_socket import BufferedSocket
from craftground.csv_logger import CsvLogger
from craftground.environment.action_space import action_v2_dict_to_message, no_op_v2
from craftground.environment.ipc_interface import IPCInterface
from craftground.proto.action_space_pb2 import ActionSpaceMessageV2
from craftground.proto.initial_environment_pb2 import HandshakeAck, InitialEnvironmentMessage
from craftground.proto.observation_space_pb2 import ObservationSpaceMessage
from craftground.protocol_version import validate_handshake_ack
import socket


class SocketIPC(IPCInterface):
    def __init__(
        self,
        logger: CsvLogger,
        initial_environment: InitialEnvironmentMessage,
        port: int,
        find_free_port: bool = True,
        *,
        listen_tcp: bool = False,
    ):
        self.logger = logger
        self.find_free_port = find_free_port
        self.listen_tcp = listen_tcp
        self.listener = None
        self.remove_orphan_java_processes()
        self.port = port if listen_tcp else self.check_port(port)
        self.sock = None
        self.initial_environment = initial_environment

    def prepare_connection(self) -> str:
        # Hold the loopback port from process launch through teardown.
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if os.name != "nt":
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                listener.bind(("127.0.0.1", self.port))
            except OSError:
                if not self.find_free_port:
                    raise
                listener.bind(("127.0.0.1", 0))
            listener.listen()
            listener.settimeout(1)
            self.port = listener.getsockname()[1]
            self.listener = listener
            self.session_token = secrets.token_hex(16)
            return self.session_token
        except BaseException:
            listener.close()
            raise

    def check_port(self, port: int) -> int:
        if os.name == "nt":
            while True:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    if s.connect_ex(("127.0.0.1", port)) == 0:  # The port is in use
                        if self.find_free_port:
                            print(
                                f"[Warning]: Port {port} is already in use. Trying another port."
                            )
                            port += 1
                        else:
                            raise ConnectionError(
                                f"Port {port} is already in use. Please choose another port."
                            )
                    else:
                        return port
        else:
            socket_path = f"/tmp/minecraftrl_{port}.sock"
            if os.path.exists(socket_path):
                if self.find_free_port:
                    print(
                        f"[Warning]: Socket file {socket_path} already exists. Trying another port."
                    )
                    while os.path.exists(socket_path):
                        port += 1
                        socket_path = f"/tmp/minecraftrl_{port}.sock"
                    print(f"Using port {socket_path}")
                    return port
                else:
                    raise FileExistsError(
                        f"Socket file {socket_path} already exists. Please choose another port."
                    )
            else:
                return port

    def _send_initial_environment(self, initial_env: InitialEnvironmentMessage):
        v = initial_env.SerializeToString()
        self.sock.send(struct.pack("<I", len(v)))
        self.sock.sendall(v)

    def send_action(
        self, action: ActionSpaceMessageV2, commands: Optional[List[str]] = None
    ):
        if not commands:
            commands = []

        self.logger.log("Sending action and commands")
        action.commands.extend(commands)
        v = action.SerializeToString()
        self.sock.send(struct.pack("<I", len(v)))
        self.sock.sendall(v)
        self.logger.log("Sent action and commands")

    def read_observation(self) -> ObservationSpaceMessage:
        self.logger.log("Reading response...")
        wait_for_runtime = not self.listen_tcp
        data_len_bytes = self.buffered_socket.read(4, wait_for_runtime)
        if len(data_len_bytes) != 4:
            raise EOFError("Minecraft disconnected before sending an observation")
        data_len = struct.unpack("<I", data_len_bytes)[0]
        data_bytes = self.buffered_socket.read(data_len, wait_for_runtime)
        if len(data_bytes) != data_len:
            raise EOFError("Minecraft disconnected during an observation")
        observation_space = ObservationSpaceMessage()
        observation_space.ParseFromString(data_bytes)
        self.logger.log(f"Got response with size {data_len}")
        return observation_space

    def is_alive(self) -> bool:
        return self.sock is not None

    def destroy(self, *, send_exit=True):
        if self.listener is not None:
            self.listener.close()
            self.listener = None
        if self.sock is None:
            return
        try:
            if send_exit:
                self.send_exit()
        finally:
            self.sock.close()
            self.sock = None
            if not self.listen_tcp:
                socket_path = f"/tmp/minecraftrl_{self.port}.sock"
                if os.path.exists(socket_path):
                    os.remove(socket_path)

    def remove_orphan_java_processes(self):  # noqa: C901
        if self.listen_tcp:
            return
        self.logger.log("Removing orphan Java processes...")
        target_directory = "/tmp"
        file_pattern = "minecraftrl_"
        file_usage = {}
        no_such_processes = 0
        access_denied_processes = 0
        for proc in psutil.process_iter(["pid", "name"]):
            try:
                for file in proc.open_files():
                    if (
                        file.path.startswith(target_directory)
                        and file_pattern in file.path
                    ):
                        if file.path not in file_usage:
                            file_usage[file.path] = []
                        file_usage[file.path].append(proc.info)
            except psutil.NoSuchProcess:
                no_such_processes += 1
                continue
            except psutil.AccessDenied:
                access_denied_processes += 1
                continue
            except Exception as e:
                print(f"Error: {e}")
                continue

        for file_path, processes in file_usage.items():
            if all(proc["name"].lower() == "java" for proc in processes):
                for proc in processes:
                    os.kill(proc["pid"], signal.SIGTERM)
                    print(f"Killed Java process {proc['pid']} using file {file_path}")
                os.remove(file_path)
                print(f"Removed {file_path}")
        print(
            f"Removed orphan Java processes: {access_denied_processes} access denied, {no_such_processes} no such process"
        )

    def send_commands(self, commands: List[str]):
        # print("Sending command")
        action_space = action_v2_dict_to_message(no_op_v2())
        action_space.commands.extend(commands)
        v = action_space.SerializeToString()
        self.sock.send(struct.pack("<I", len(v)))
        self.sock.sendall(v)
        # print("Sent command")

    def send_action_and_commands(
        self,
        action_v2: Dict[str, Union[bool, float]],
        commands: List[str],
    ):
        self.logger.log("Sending action and commands")
        action_space = self.action_v2_dict_to_message(action_v2)

        action_space.commands.extend(commands)
        v = action_space.SerializeToString()
        self.sock.send(struct.pack("<I", len(v)))
        self.sock.sendall(v)
        self.logger.log("Sent action and commands")

    def send_fastreset2(self, extra_commands: List[str] = None):
        extra_cmd_str = ""
        if extra_commands is not None:
            extra_cmd_str = ";".join(extra_commands)
        self.send_commands([f"fastreset {extra_cmd_str}"])

    def send_respawn2(self):
        self.send_commands(["respawn"])

    def send_exit(self):
        self.send_commands(["exit"])

    # Java only sends the ack after checkRenderBackend runs, which needs a world to already be up
    # (see EnvironmentInitializer.checkRenderBackend) - that can take much longer than the 30s
    # timeout _connect_server sets for steady-state action/observation reads, so this read uses
    # its own generous timeout instead of inheriting the connect-time one.

    def _read_handshake_ack(self) -> HandshakeAck:
        previous_timeout = self.sock.gettimeout()
        self.sock.settimeout(self.HANDSHAKE_ACK_TIMEOUT_SECONDS)
        try:
            data_len_bytes = self.buffered_socket.read(4)
            if len(data_len_bytes) != 4:
                raise EOFError("Minecraft disconnected before acknowledging the handshake")
            data_len = struct.unpack("<I", data_len_bytes)[0]
            if data_len > 65536:
                raise ValueError("Invalid Minecraft handshake frame size")
            data_bytes = self.buffered_socket.read(data_len)
            if len(data_bytes) != data_len:
                raise EOFError("Minecraft disconnected during the handshake")
        finally:
            self.sock.settimeout(previous_timeout)
        ack = HandshakeAck()
        ack.ParseFromString(data_bytes)
        return ack

    def start_communication(self, server_event: threading.Event):
        self._connect_server(server_event)
        self.buffered_socket = BufferedSocket(self.sock)
        self._send_initial_environment(self.initial_environment)
        self.logger.log("Sent initial environment")
        ack = self._read_handshake_ack()
        self.logger.log(
            f"Received handshake ack: protocol_version={ack.protocol_version} "
            f"minecraft_version={ack.minecraft_version} render_backend={ack.render_backend} "
            f"capabilities={list(ack.capabilities)}"
        )
        validate_handshake_ack(ack, self.initial_environment.screen_encoding_mode)

    def _connect_server(self, server_event: threading.Event):
        if self.listen_tcp:
            self._accept_runtime(server_event)
            return
        wait_time = 1
        next_output = 1  # 3 7 15 31 63 127 255  seconds passed
        while not server_event.is_set():
            try:
                if os.name == "nt":
                    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    s.connect(("127.0.0.1", self.port))
                    s.settimeout(30)
                    self.sock = s
                    return
                else:
                    socket_path = f"/tmp/minecraftrl_{self.port}.sock"
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    s.connect(socket_path)
                    # s.connect(("127.0.0.1", port))
                    s.settimeout(30)
                    self.sock = s
                    return
            except (ConnectionRefusedError, FileNotFoundError):
                if wait_time == next_output:
                    print(
                        f"Waiting for server on port {self.port}...",
                    )
                    next_output *= 2
                    if next_output > 1024:
                        raise Exception("Server not started within 1024 seconds")
                wait_time += 1
                time.sleep(1)
        raise RuntimeError("Minecraft process failed to start")

    def _accept_runtime(self, server_event: threading.Event):
        token = self.session_token.encode("ascii")
        deadline = time.monotonic() + self.HANDSHAKE_ACK_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            if server_event.is_set():
                raise RuntimeError("Minecraft process failed to start")
            try:
                conn, _ = self.listener.accept()
            except socket.timeout:
                continue
            # The listener can receive unrelated localhost probes on the default port.
            conn.settimeout(1)
            try:
                if BufferedSocket(conn).read(len(token)) != token:
                    conn.close()
                    continue
            except (socket.timeout, ConnectionError):
                conn.close()
                continue
            conn.settimeout(30)
            self.sock = conn
            return
        raise TimeoutError("Minecraft did not connect to the loopback listener")
