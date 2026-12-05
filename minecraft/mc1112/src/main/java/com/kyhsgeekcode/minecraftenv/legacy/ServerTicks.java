package com.kyhsgeekcode.minecraftenv.legacy;

import java.util.concurrent.TimeUnit;

/** Parks the integrated server between observations. The client grants one tick per action. */
final class ServerTicks {
    private static final long TIMEOUT_NANOS = TimeUnit.SECONDS.toNanos(20);
    private boolean enabled;
    private boolean stopped;
    private boolean parked;
    private boolean permit;
    private boolean complete;

    synchronized void enable() throws InterruptedException {
        enabled = true;
        long deadline = System.nanoTime() + TIMEOUT_NANOS;
        while (!parked && !stopped) {
            waitUntil(deadline);
        }
    }

    synchronized boolean enter() throws InterruptedException {
        if (!enabled || stopped) {
            return false;
        }
        parked = true;
        notifyAll();
        while (!permit && !stopped) {
            wait();
        }
        parked = false;
        permit = false;
        return !stopped;
    }

    synchronized void leave() {
        complete = true;
        notifyAll();
    }

    synchronized void advance() throws InterruptedException {
        complete = false;
        permit = true;
        notifyAll();
        long deadline = System.nanoTime() + TIMEOUT_NANOS;
        while (!complete && !stopped) {
            waitUntil(deadline);
        }
    }

    synchronized void close() {
        stopped = true;
        notifyAll();
    }

    private void waitUntil(long deadline) throws InterruptedException {
        long remaining = deadline - System.nanoTime();
        if (remaining <= 0) {
            throw new IllegalStateException("Timed out waiting for the Minecraft 1.11.2 server tick");
        }
        TimeUnit.NANOSECONDS.timedWait(this, remaining);
    }
}
