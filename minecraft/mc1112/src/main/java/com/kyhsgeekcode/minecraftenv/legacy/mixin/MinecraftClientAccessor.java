package com.kyhsgeekcode.minecraftenv.legacy.mixin;

import java.util.Queue;
import java.util.concurrent.FutureTask;
import net.minecraft.client.MinecraftClient;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(MinecraftClient.class)
public interface MinecraftClientAccessor {
    @Accessor("tasks")
    Queue<FutureTask<?>> craftgroundTasks();
}
