package com.kyhsgeekcode.minecraftenv.mixin;

import com.kyhsgeekcode.minecraftenv.FramebufferCapturer;
import com.kyhsgeekcode.minecraftenv.GameRendererDepthCaptureMixinGetterInterface;
import com.mojang.blaze3d.systems.RenderSystem;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.render.RenderTickCounter;
import net.minecraft.client.util.Window;
import org.lwjgl.opengl.GL11;
import org.lwjgl.opengl.GL13;
import org.lwjgl.opengl.GL20;
import org.lwjgl.opengl.GL30;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;


@Mixin(net.minecraft.client.render.GameRenderer.class)
public class GameRendererDepthCaptureMixin implements GameRendererDepthCaptureMixinGetterInterface {
    @Unique
    private float[] lastDepthBuffer = null;

    @Inject(
            method = "renderWorld",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/minecraft/client/render/WorldRenderer;render(Lnet/minecraft/client/render/RenderTickCounter;ZLnet/minecraft/client/render/Camera;Lnet/minecraft/client/render/GameRenderer;Lnet/minecraft/client/render/LightmapTextureManager;Lorg/joml/Matrix4f;Lorg/joml/Matrix4f;)V",
                    shift = At.Shift.AFTER
            )
    )
    private void afterRenderWorld(
            RenderTickCounter tickCounter,
            CallbackInfo ci
    ) {
        if (!FramebufferCapturer.INSTANCE.getShouldCaptureDepth()) {
            return;
        }
        if (!RenderSystem.isOnRenderThread()) {
            throw new IllegalStateException("Call on render thread");
        }
        if (!FramebufferCapturer.INSTANCE.checkGLEW()) {
            throw new RuntimeException("GLEW not initialized");
        }
        // Capture now: a RenderSystem.recordRenderCall runs after renderWorld clears the depth
        // buffer for the hand and the GUI, so it only ever read the cleared far plane.
        MinecraftClient client = MinecraftClient.getInstance();
        Window window = client.getWindow();
        // GlStateManager caches these bindings; put back everything the native capture changes so
        // the hand and the GUI render into the right framebuffer with the right textures.
        int previousFramebuffer = GL11.glGetInteger(GL30.GL_FRAMEBUFFER_BINDING);
        int previousProgram = GL11.glGetInteger(GL20.GL_CURRENT_PROGRAM);
        int previousActiveTexture = GL11.glGetInteger(GL13.GL_ACTIVE_TEXTURE);
        GL13.glActiveTexture(GL13.GL_TEXTURE0);
        int previousTexture = GL11.glGetInteger(GL11.GL_TEXTURE_BINDING_2D);
        int[] previousViewport = new int[4];
        GL11.glGetIntegerv(GL11.GL_VIEWPORT, previousViewport);

        lastDepthBuffer = FramebufferCapturer.INSTANCE.captureDepthImpl(
                client.getFramebuffer().fbo,
                window.getFramebufferWidth(),
                window.getFramebufferHeight(),
                FramebufferCapturer.INSTANCE.getRequiresDepthConversion(),
                0.05f,
                client.options.getViewDistance().getValue() * 4.0f
        );

        GL30.glBindFramebuffer(GL30.GL_FRAMEBUFFER, previousFramebuffer);
        GL20.glUseProgram(previousProgram);
        GL11.glBindTexture(GL11.GL_TEXTURE_2D, previousTexture);
        GL13.glActiveTexture(previousActiveTexture);
        GL11.glViewport(previousViewport[0], previousViewport[1], previousViewport[2], previousViewport[3]);
    }

    @Override
    public float[] minecraftEnv$getLastDepthBuffer() {
        return lastDepthBuffer;
    }
}
