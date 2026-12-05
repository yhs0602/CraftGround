package com.kyhsgeekcode.minecraftenv.legacy;

import com.google.protobuf.UnsafeByteOperations;
import com.kyhsgeekcode.minecraftenv.legacy.mixin.ClientConnectionAccessor;
import com.kyhsgeekcode.minecraftenv.legacy.mixin.MinecraftClientAccessor;
import com.kyhsgeekcode.minecraftenv.legacy.mixin.WorldRendererAccessor;
import com.kyhsgeekcode.minecraftenv.proto.ActionSpace.ActionSpaceMessageV2;
import com.kyhsgeekcode.minecraftenv.proto.InitialEnvironment.HandshakeAck;
import com.kyhsgeekcode.minecraftenv.proto.InitialEnvironment.InitialEnvironmentMessage;
import com.kyhsgeekcode.minecraftenv.proto.ObservationSpace.ObservationSpaceMessage;
import io.netty.channel.Channel;
import java.io.EOFException;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Queue;
import java.util.Random;
import java.util.UUID;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Future;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.gl.Framebuffer;
import net.minecraft.client.network.ClientPlayNetworkHandler;
import net.minecraft.client.option.GameOptions;
import net.minecraft.client.option.KeyBinding;
import net.minecraft.entity.player.ClientPlayerEntity;
import net.minecraft.entity.player.ServerPlayerEntity;
import net.minecraft.server.integrated.IntegratedServer;
import net.minecraft.util.Util;
import net.minecraft.util.math.BlockPos;
import net.minecraft.world.Difficulty;
import net.minecraft.world.GameMode;
import net.minecraft.world.level.LevelGeneratorType;
import net.minecraft.world.level.LevelInfo;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;
import org.lwjgl.BufferUtils;
import org.lwjgl.opengl.Display;
import org.lwjgl.opengl.GL11;

public final class LegacyEnvironment {
    private static final Logger LOGGER = LogManager.getLogger("CraftGround");
    private static volatile LegacyEnvironment instance;
    private static final long EMPTY_WORLD_WARMUP_NANOS = TimeUnit.SECONDS.toNanos(5);

    private final MinecraftClient client;
    private final SocketMessages messages;
    private final InitialEnvironmentMessage config;
    private final ServerTicks ticks = new ServerTicks();
    private final ByteBuffer pixels;
    private boolean worldStarted;
    private Future<?> setup;
    private long emptyWorldReadyAt;
    // Read by the server thread after ServerTicks.enable() publishes it.
    private UUID playerId;
    // Written by the server thread before ServerTicks.leave() publishes it.
    private Channel serverChannel;
    private volatile boolean active;
    private volatile boolean closed;
    // Published to the server by the monitor in ServerTicks.advance().
    private List<String> commands = Collections.emptyList();

    private LegacyEnvironment(MinecraftClient client, SocketMessages messages, InitialEnvironmentMessage config) {
        this.client = client;
        this.messages = messages;
        this.config = config;
        int width = config.getImageSizeX();
        int height = config.getImageSizeY();
        if (width <= 0 || height <= 0) {
            throw new IllegalArgumentException("RGB dimensions must be positive");
        }
        pixels = BufferUtils.createByteBuffer(Math.multiplyExact(Math.multiplyExact(width, height), 3));
        client.width = width;
        client.height = height;
        Runtime.getRuntime().addShutdownHook(new Thread(() -> close(), "CraftGround shutdown"));
    }

    public static void connect(MinecraftClient client) {
        String port = System.getenv("PORT");
        String token = System.getenv("CRAFTGROUND_MC1112_TOKEN");
        if (port == null || token == null) {
            return;
        }
        try {
            SocketMessages messages = new SocketMessages(Integer.parseInt(port), token);
            try {
                InitialEnvironmentMessage config = messages.read(InitialEnvironmentMessage.parser());
                instance = new LegacyEnvironment(client, messages, config);
            } catch (IOException | RuntimeException error) {
                messages.close();
                throw error;
            }
        } catch (IOException error) {
            throw new UncheckedIOException(error);
        }
    }

    public static LegacyEnvironment instance() {
        return instance;
    }

    public static boolean isControlled() {
        LegacyEnvironment environment = instance;
        return environment != null && environment.active && !environment.closed;
    }

    public boolean beginFrame() {
        if (!worldStarted) {
            startWorld();
            worldStarted = true;
        }
        if (!active) {
            return true;
        }
        if (Display.isCloseRequested()) {
            return stop();
        }
        try {
            ActionSpaceMessageV2 action = messages.read(ActionSpaceMessageV2.parser());
            if (action.getCommandsList().contains("exit")) {
                return stop();
            }
            commands = action.getCommandsList();
            if (commands.contains("respawn")) {
                commands = new ArrayList<>(action.getCommandsCount());
                for (String command : action.getCommandsList()) {
                    if (command.equals("respawn")) {
                        client.player.requestRespawn();
                    } else {
                        commands.add(command);
                    }
                }
            }
            applyInput(action);
            return true;
        } catch (EOFException error) {
            return stop();
        } catch (IOException error) {
            LOGGER.warn("CraftGround connection closed", error);
            return stop();
        }
    }

    private void startWorld() {
        client.options.pauseOnLostFocus = false;
        client.options.vsync = false;
        Display.setVSyncEnabled(false);
        client.options.maxFramerate = (int) GameOptions.Option.MAX_FPS.getMaxValue();
        client.options.viewDistance = Math.max(2, Math.min(config.getRenderDistance(), 32));
        client.options.hudHidden = config.getHudHidden();
        client.options.fov = config.getFov();
        client.options.snopperEnabled = false;
        LevelGeneratorType generator;
        switch (config.getWorldType()) {
            case SUPERFLAT:
                generator = LevelGeneratorType.FLAT;
                break;
            case LARGE_BIOMES:
                generator = LevelGeneratorType.LARGE_BIOMES;
                break;
            case AMPLIFIED:
                generator = LevelGeneratorType.AMPLIFIED;
                break;
            default:
                generator = LevelGeneratorType.DEFAULT;
        }
        GameMode gameMode = config.getGamemodeValue() == 2 ? GameMode.CREATIVE : GameMode.SURVIVAL;
        LevelInfo level = new LevelInfo(seed(config.getSeed()), gameMode, config.getGenerateStructures(),
            config.getGamemodeValue() == 1, generator).setGeneratorOptions(config.getWorldTypeArgs()).enableCommands();
        if (config.getBonusChest()) {
            level.setBonusChest();
        }
        client.startIntegratedServer("craftground", "CraftGround", level);
    }

    private static long seed(String value) {
        if (value.isEmpty()) {
            return new Random().nextLong();
        }
        try {
            return Long.parseLong(value);
        } catch (NumberFormatException error) {
            return value.hashCode();
        }
    }

    public void afterClientTicks() {
        if (!active) {
            return;
        }
        try {
            ticks.advance();
        } catch (InterruptedException error) {
            Thread.currentThread().interrupt();
            stop();
            return;
        }
        applyServerPackets();
    }

    /** Applies the packets of the server tick that just completed, so the observation reflects them. */
    private void applyServerPackets() {
        // The server queued them on its channel's event loop. Netty then hands them to the client
        // loop, which queues their handlers for the render thread.
        awaitEventLoop(serverChannel);
        ClientPlayNetworkHandler handler = client.getNetworkHandler();
        if (handler != null) {
            awaitEventLoop(((ClientConnectionAccessor) handler.getClientConnection()).craftgroundChannel());
        }
        Queue<FutureTask<?>> tasks = ((MinecraftClientAccessor) client).craftgroundTasks();
        synchronized (tasks) {
            while (!tasks.isEmpty()) {
                Util.executeTask(tasks.poll(), LOGGER);
            }
        }
    }

    private static void awaitEventLoop(Channel channel) {
        if (channel != null && channel.isOpen()
            && !channel.eventLoop().submit(() -> { }).awaitUninterruptibly(5, TimeUnit.SECONDS)) {
            LOGGER.warn("Timed out waiting for the Minecraft 1.11.2 network thread");
        }
    }

    public void beforeRender() {
        // Keep the render target at the requested size even when the window is resized.
        Framebuffer frame = client.getFramebuffer();
        int width = config.getImageSizeX();
        int height = config.getImageSizeY();
        if (frame.viewportWidth != width || frame.viewportHeight != height) {
            frame.resize(width, height);
            frame.bind(true);
            client.width = width;
            client.height = height;
        }
    }

    public boolean beginServerTick(IntegratedServer server) {
        try {
            if (!ticks.enter()) {
                return false;
            }
            runCommands(server, commands);
            return true;
        } catch (InterruptedException error) {
            Thread.currentThread().interrupt();
            ticks.close();
            return false;
        }
    }

    public void endServerTick(IntegratedServer server) {
        ServerPlayerEntity player = server.getPlayerManager().getPlayer(playerId);
        serverChannel = player == null ? null
            : ((ClientConnectionAccessor) player.networkHandler.connection).craftgroundChannel();
        ticks.leave();
    }

    public void afterRender() {
        if (closed || client.world == null || client.player == null || client.getServer() == null) {
            return;
        }
        try {
            if (!active) {
                if (!prepareFirstObservation()) {
                    return;
                }
                playerId = client.player.getUuid();
                ticks.enable();
                active = true;
                String renderer = GL11.glGetString(GL11.GL_RENDERER);
                LOGGER.info("CraftGround OpenGL renderer: {}", renderer);
                messages.write(HandshakeAck.newBuilder().setProtocolVersion(1).setMinecraftVersion("1.11.2")
                    .setRenderBackend("opengl").addCapabilities("rgb").build());
            }
            messages.write(observe());
        } catch (IOException error) {
            LOGGER.warn("CraftGround could not send an observation", error);
            stop();
        } catch (InterruptedException error) {
            Thread.currentThread().interrupt();
            stop();
        } catch (ExecutionException error) {
            close();
            throw new IllegalStateException("Failed to initialize the Minecraft 1.11.2 world", error.getCause());
        }
    }

    private boolean prepareFirstObservation() throws ExecutionException, InterruptedException {
        IntegratedServer server = client.getServer();
        if (setup == null) {
            if (client.currentScreen != null) {
                return false;
            }
            client.focused = true;
            KeyBinding.releaseAllKeys();
            setup = server.submit(() -> {
                server.setDifficulty(Difficulty.byOrdinal(config.getDifficultyValue()));
                runCommands(server, config.getInitialExtraCommandsList());
            });
            return false;
        }
        if (!setup.isDone()) {
            return false;
        }
        if (((WorldRendererAccessor) client.worldRenderer).craftgroundCompletedChunks() == 0) {
            // Compiled all-air sections do not count as completed. Accept a world whose terrain
            // builds are idle once the player's chunk has arrived and a warmup has passed.
            long now = System.nanoTime();
            if (emptyWorldReadyAt == 0) {
                emptyWorldReadyAt = now + EMPTY_WORLD_WARMUP_NANOS;
            }
            if (now - emptyWorldReadyAt < 0 || !client.worldRenderer.method_12339()
                || client.world.getChunk(new BlockPos(client.player)).isEmpty()) {
                return false;
            }
        }
        setup.get();
        return true;
    }

    private static void runCommands(IntegratedServer server, List<String> commands) {
        for (String command : commands) {
            String trimmed = command.trim();
            if (!trimmed.isEmpty()) {
                server.getCommandManager().execute(server, trimmed);
            }
        }
    }

    private void applyInput(ActionSpaceMessageV2 action) {
        GameOptions options = client.options;
        setKey(options.forwardKey, action.getForward());
        setKey(options.backKey, action.getBack());
        setKey(options.leftKey, action.getLeft());
        setKey(options.rightKey, action.getRight());
        setKey(options.jumpKey, action.getJump());
        setKey(options.sneakKey, action.getSneak());
        setKey(options.sprintKey, action.getSprint());
        setKey(options.attackKey, action.getAttack());
        setKey(options.useKey, action.getUse());
        setKey(options.dropKey, action.getDrop());
        if (action.getInventory() && !options.inventoryKey.isPressed() && client.currentScreen != null) {
            client.player.closeScreen();
            // Hold the key without queuing a press, which would reopen the inventory.
            KeyBinding.setKeyPressed(options.inventoryKey.getCode(), true);
        } else {
            setKey(options.inventoryKey, action.getInventory());
        }
        boolean[] slots = {action.getHotbar1(), action.getHotbar2(), action.getHotbar3(), action.getHotbar4(),
            action.getHotbar5(), action.getHotbar6(), action.getHotbar7(), action.getHotbar8(), action.getHotbar9()};
        for (int slot = 0; slot < slots.length; slot++) {
            setKey(options.hotbarKeys[slot], slots[slot]);
        }

        // The vanilla helper takes mouse units and inverts vertical motion.
        if (client.currentScreen == null) {
            client.player.increaseTransforms(action.getCameraYaw() / 0.15F, -action.getCameraPitch() / 0.15F);
        }
    }

    private static void setKey(KeyBinding key, boolean pressed) {
        if (pressed && !key.isPressed()) {
            KeyBinding.onKeyPressed(key.getCode());
        }
        KeyBinding.setKeyPressed(key.getCode(), pressed);
    }

    private ObservationSpaceMessage observe() {
        ClientPlayerEntity player = client.player;
        ObservationSpaceMessage.Builder observation = ObservationSpaceMessage.newBuilder()
            .setX(player.x).setY(player.y).setZ(player.z).setYaw(player.yaw).setPitch(player.pitch)
            .setHealth(player.getHealth()).setFoodLevel(player.getHungerManager().getFoodLevel())
            .setSaturationLevel(player.getHungerManager().getSaturationLevel()).setIsDead(!player.isAlive())
            .setIsOnGround(player.onGround).setExperience(player.totalExperience)
            .setWorldTime(client.getServer().getWorld(0).getLastUpdateTime());
        pixels.clear();
        int width = config.getImageSizeX();
        int height = config.getImageSizeY();
        if (width % 8 == 0) {
            // Every legal pack alignment divides this row size.
            GL11.glReadPixels(0, 0, width, height, GL11.GL_RGB, GL11.GL_UNSIGNED_BYTE, pixels);
        } else {
            int previousAlignment = GL11.glGetInteger(GL11.GL_PACK_ALIGNMENT);
            try {
                GL11.glPixelStorei(GL11.GL_PACK_ALIGNMENT, 1);
                GL11.glReadPixels(0, 0, width, height, GL11.GL_RGB, GL11.GL_UNSIGNED_BYTE, pixels);
            } finally {
                GL11.glPixelStorei(GL11.GL_PACK_ALIGNMENT, previousAlignment);
            }
        }
        // The render thread writes and flushes the message before reusing this direct buffer.
        return observation.setImage(UnsafeByteOperations.unsafeWrap(pixels)).build();
    }

    private boolean stop() {
        close();
        client.scheduleStop();
        return false;
    }

    public synchronized void close() {
        if (!closed) {
            closed = true;
            ticks.close();
            try {
                messages.close();
            } catch (IOException error) {
                LOGGER.debug("Failed to close the CraftGround connection", error);
            }
        }
    }
}
