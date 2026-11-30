package com.kyhsgeekcode.minecraftenv.mixin;

import com.kyhsgeekcode.minecraftenv.MinecraftEnv;
import com.mojang.blaze3d.platform.Window;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.renderpearl.api.device.GpuSurface;
import com.mojang.renderpearl.api.device.SurfaceException;
import net.minecraft.client.Minecraft;
import org.lwjgl.sdl.SDLVideo;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.ModifyArg;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

// renderFrame() blits and presents only when a window image is acquired. An acquired image must
// be presented before the next renderFrame() can proceed, so skip acquisition when SDL is
// offscreen or when the Cocoa Vulkan window is minimized.
// Capture still brackets CommandEncoder.submit() to deliver the frame rendered for this step.
@Mixin(Minecraft.class)
public class RenderMixin {
  @Shadow @Final private Window window;

  @Unique private boolean craftground$surfaceModeInitialized;
  @Unique private boolean craftground$offscreen;
  @Unique private boolean craftground$cocoaVulkan;

  @Redirect(
      method = "renderFrame",
      at =
          @At(
              value = "INVOKE",
              target = "Lcom/mojang/renderpearl/api/device/GpuSurface;acquireNextTexture()V"))
  private void acquireWindowTexture(GpuSurface surface) throws SurfaceException {
    // The first acquisition occurs after SDL has initialized the video driver.
    if (!craftground$surfaceModeInitialized) {
      String driver = SDLVideo.SDL_GetCurrentVideoDriver();
      craftground$offscreen = "offscreen".equals(driver);
      craftground$cocoaVulkan =
          "cocoa".equals(driver)
              && "Vulkan".equals(RenderSystem.getDevice().getDeviceInfo().backendName());
      craftground$surfaceModeInitialized = true;
    }
    if (!craftground$offscreen && !(craftground$cocoaVulkan && window.isIconified())) {
      surface.acquireNextTexture();
    }
  }

  @ModifyArg(
      method = "renderFrame",
      at =
          @At(
              value = "INVOKE",
              target =
                  "Lcom/mojang/renderpearl/api/device/GpuSurface$PresentMode;"
                      + "getSupportedVsyncMode(Ljava/util/Collection;Z)"
                      + "Lcom/mojang/renderpearl/api/device/GpuSurface$PresentMode;"),
      index = 1)
  private boolean disableVsync(boolean enabled) {
    // The constructor renders before any client tick can change the options.
    return false;
  }

  @Redirect(
      method = "renderFrame",
      at =
          @At(
              value = "INVOKE",
              target = "Lnet/minecraft/client/FramerateLimiter;limitDisplayFPS(I)V"))
  private void skipFramerateLimit(int framerateLimit) {
    // do nothing - a headless step must never sleep waiting for a display refresh
  }

  // Only used by the backend-neutral (Vulkan-capable) capture path; the OpenGL path does all its
  // work in captureAfterSubmit below and this is a no-op for it.
  //
  // Blaze3D readbacks have to be *recorded*, and their fence *armed*, before the submission they
  // ride on. GpuFence captures the encoder's current submit index at creation time and
  // awaitCompletion() blocks until that index has been both submitted and completed - so a fence
  // created after submit() would name a submission that hasn't been issued yet and simply hang.
  // Hence this second hook, immediately before the same submit() call the one below follows.
  // See docs/26_2_vulkan_capture.md.
  @Inject(
      method = "renderFrame",
      at =
          @At(
              value = "INVOKE",
              target = "Lcom/mojang/renderpearl/api/commands/CommandEncoder;submit()V",
              shift = At.Shift.BEFORE))
  private void captureBeforeSubmit(boolean advanceGameTime, CallbackInfo ci) {
    MinecraftEnv.onBeforeSubmitCapture();
  }

  @Inject(
      method = "renderFrame",
      at =
          @At(
              value = "INVOKE",
              target = "Lcom/mojang/renderpearl/api/commands/CommandEncoder;submit()V",
              shift = At.Shift.AFTER))
  private void captureAfterSubmit(boolean advanceGameTime, CallbackInfo ci) {
    // W1 (26_2_phase2_plan.md §2.2): the frame boundary the capture point moves to. Fires on every
    // frame; MinecraftEnv.onPresentCapture() is a no-op unless the preceding END_LEVEL_TICK marked
    // an observation as pending, so world-load frames (and any frame outside a step) cost nothing.
    MinecraftEnv.onPresentCapture();
  }
}
