package com.kyhsgeekcode.minecraftenv.legacy;

import com.google.protobuf.MessageLite;
import com.google.protobuf.Parser;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.Closeable;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.nio.charset.StandardCharsets;

final class SocketMessages implements Closeable {
    private static final int MAX_REQUEST_BYTES = 16 * 1024 * 1024;

    private final Socket socket = new Socket();
    private final DataInputStream input;
    private final DataOutputStream output;

    SocketMessages(int port, String sessionToken) throws IOException {
        try {
            socket.connect(new InetSocketAddress("127.0.0.1", port), 5000);
            socket.setTcpNoDelay(true);
            input = new DataInputStream(new BufferedInputStream(socket.getInputStream()));
            output = new DataOutputStream(new BufferedOutputStream(socket.getOutputStream()));
            output.write(sessionToken.getBytes(StandardCharsets.US_ASCII));
            output.flush();
        } catch (IOException error) {
            socket.close();
            throw error;
        }
    }

    <T extends MessageLite> T read(Parser<T> parser) throws IOException {
        int size = Integer.reverseBytes(input.readInt());
        if (size < 0 || size > MAX_REQUEST_BYTES) {
            throw new IOException("Invalid CraftGround message size: " + size);
        }
        byte[] bytes = new byte[size];
        input.readFully(bytes);
        return parser.parseFrom(bytes);
    }

    void write(MessageLite message) throws IOException {
        output.writeInt(Integer.reverseBytes(message.getSerializedSize()));
        message.writeTo(output);
        output.flush();
    }

    @Override
    public void close() throws IOException {
        socket.close();
    }
}
