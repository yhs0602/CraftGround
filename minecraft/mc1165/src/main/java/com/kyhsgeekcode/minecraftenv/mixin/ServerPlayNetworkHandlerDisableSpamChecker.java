package com.kyhsgeekcode.minecraftenv.mixin;

import net.minecraft.network.packet.c2s.play.ChatMessageC2SPacket;
import net.minecraft.server.network.ServerPlayNetworkHandler;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

// 1.16.5 has no checkForSpam(); the kick check is inline on messageCooldown in onGameMessage.
@Mixin(ServerPlayNetworkHandler.class)
public class ServerPlayNetworkHandlerDisableSpamChecker {
  @Shadow private int messageCooldown;

  @Inject(method = "onGameMessage", at = @At("HEAD"))
  private void resetMessageCooldown(ChatMessageC2SPacket packet, CallbackInfo ci) {
    this.messageCooldown = 0;
  }
}
