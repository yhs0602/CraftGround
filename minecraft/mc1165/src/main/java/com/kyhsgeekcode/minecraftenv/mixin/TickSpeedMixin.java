package com.kyhsgeekcode.minecraftenv.mixin;

import net.minecraft.client.render.RenderTickCounter;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

// Advance exactly one client tick per rendered frame, independent of wall-clock time
// (same behavior as mc121's TickSpeedMixin on RenderTickCounter.Dynamic).
@Mixin(RenderTickCounter.class)
public class TickSpeedMixin {
  @Shadow public float tickDelta;
  @Shadow public float lastFrameDuration;
  @Shadow private long prevTimeMillis;

  @Inject(method = "beginRenderTick", at = @At("HEAD"), cancellable = true)
  private void beginRenderTick(long timeMillis, CallbackInfoReturnable<Integer> cir) {
    this.lastFrameDuration = 1;
    this.prevTimeMillis = timeMillis;
    this.tickDelta += this.lastFrameDuration;
    int i = (int) this.tickDelta;
    this.tickDelta -= (float) i;
    cir.setReturnValue(i);
  }
}
