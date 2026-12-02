package com.kyhsgeekcode.minecraftenv.mixin;

import com.kyhsgeekcode.minecraftenv.GetMessagesInterface;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.network.ClientPlayNetworkHandler;
import net.minecraft.client.world.ClientWorld;
import net.minecraft.entity.Entity;
import net.minecraft.network.packet.s2c.play.CombatEventS2CPacket;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

// 1.16.5 reports deaths through CombatEventS2CPacket(ENTITY_DIED) instead of DeathMessageS2CPacket.
@Mixin(ClientPlayNetworkHandler.class)
public class ClientPlayNetworkHandlerMixin implements GetMessagesInterface {
  @Shadow private ClientWorld world;
  @Shadow private MinecraftClient client;

  @Inject(method = "onCombatEvent", at = @At("HEAD"))
  public void onCombatEvent(CombatEventS2CPacket packet, CallbackInfo ci) {
    if (packet.type != CombatEventS2CPacket.Type.ENTITY_DIED || this.world == null) {
      return;
    }
    Entity entity = this.world.getEntityById(packet.entityId);
    if (entity == this.client.player && packet.deathMessage != null) {
      this.lastDeathMessage.clear();
      this.lastDeathMessage.add(packet.deathMessage.getString());
    }
  }
}
