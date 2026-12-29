#!/usr/bin/env python3

import carla
import time

def clear_world():
    client = carla.Client("localhost", 2000)
    client.set_timeout(10.0)

    world = client.get_world()

    print("🧹 Clearing CARLA world...")

    # Disable synchronous mode (safety)
    settings = world.get_settings()
    if settings.synchronous_mode:
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)

    actors = world.get_actors()

    destroyed = 0
    for actor in actors:
        if actor.type_id.startswith(("vehicle.", "sensor.", "walker.", "controller.ai.walker")):
            try:
                actor.destroy()
                destroyed += 1
            except RuntimeError:
                pass

    print(f"✅ Destroyed {destroyed} actors")

    # Give physics time to settle
    time.sleep(1.0)

    print("🌍 World is clean and idle.")

if __name__ == "__main__":
    clear_world()
