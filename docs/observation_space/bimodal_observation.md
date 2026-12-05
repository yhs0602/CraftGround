---
title: Bimodal Observation
parent: Observation Space
---

# Bimodal Observation

Use `obs["rgb"]` for the rendered view and `obs["full"]` for sound observations.

- `obs["full"].sound_subtitles` contains Minecraft sound translation keys and source positions. Use the agent's yaw to express those positions relative to its view.
- `obs["full"].audio_waveform` contains the actual game audio when PCM capture is enabled. CraftGround 2.9.2 supports this on Minecraft 1.21, 26.2, and 26.3. [Enable capture and decode the stereo samples](index.md#audiowaveform)
