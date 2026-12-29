#!/usr/bin/env python3
import time
import carla

def set_sunny_weather(host="localhost", port=2000):
    client = carla.Client(host, port)
    client.set_timeout(30.0)  # ✅ give CARLA time

    # ✅ Retry a few times in case the map is still loading
    last_err = None
    for _ in range(10):
        try:
            world = client.get_world()
            break
        except RuntimeError as e:
            last_err = e
            time.sleep(1.0)
    else:
        raise RuntimeError(
            "Could not connect to CARLA after retries. "
            "Make sure CarlaUE4 is running and fully loaded."
        ) from last_err

    # ✅ Set sunny-ish weather
    world.set_weather(carla.WeatherParameters(
        cloudiness=0.0,
        precipitation=0.0,
        precipitation_deposits=0.0,
        wetness=0.0,
        fog_density=0.0,
        fog_distance=0.0,
        wind_intensity=5.0,
        sun_altitude_angle=75.0,  # high sun
        sun_azimuth_angle=0.0
    ))

    print("✅ Sunny weather applied")

if __name__ == "__main__":
    set_sunny_weather()
