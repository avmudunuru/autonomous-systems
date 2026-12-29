#!/usr/bin/env python3
import time
import random
import carla

def weather_tuple(w: carla.WeatherParameters):
    return (
        float(w.cloudiness), float(w.precipitation), float(w.precipitation_deposits),
        float(w.wetness), float(w.fog_density), float(w.fog_distance),
        float(w.wind_intensity), float(w.sun_altitude_angle), float(w.sun_azimuth_angle)
    )

def almost_equal(a, b, tol=1e-2):
    return all(abs(x - y) < tol for x, y in zip(a, b))

def make_sunny():
    return carla.WeatherParameters(
        cloudiness=0.0,
        precipitation=0.0,
        precipitation_deposits=0.0,
        wetness=0.0,
        fog_density=0.0,
        fog_distance=0.0,
        wind_intensity=5.0,
        sun_altitude_angle=75.0,
        sun_azimuth_angle=0.0
    )

def make_cloudy():
    return carla.WeatherParameters(
        cloudiness=30.0,
        precipitation=0.0,
        precipitation_deposits=0.0,
        wetness=0.0,
        fog_density=30.0,
        fog_distance=0.0,
        wind_intensity=5.0,
        sun_altitude_angle=40.0,
        sun_azimuth_angle=0.0
    )

def make_rainy():
    return carla.WeatherParameters(
        cloudiness=70.0,
        precipitation=80.0,
        precipitation_deposits=80.0,
        wetness=90.0,
        fog_density=20.0,
        fog_distance=0.0,
        wind_intensity=20.0,
        sun_altitude_angle=40.0,
        sun_azimuth_angle=0.0
    )

def main(host="localhost", port=2000, min_hold_s=5, max_hold_s=10):
    client = carla.Client(host, port)
    client.set_timeout(20.0)
    world = client.get_world()

    presets = [
        ("SUNNY", make_sunny),
        ("CLOUDY", make_cloudy),
        ("RAINY", make_rainy),
    ]

    last_set_sig = None
    last_name = None

    print("🌦️ Weather daemon running. Switching every 5–10 seconds.")
    print("   Rule: never pick the same weather twice in a row.")
    print("   It will EXIT if another script changes weather.")

    while True:
        # If someone else changed weather since we set it -> exit
        if last_set_sig is not None:
            cur_sig = weather_tuple(world.get_weather())
            if not almost_equal(cur_sig, last_set_sig, tol=1e-2):
                print("🛑 Detected external weather change. Exiting daemon.")
                return

        # Choose from the OTHER TWO options (no immediate repeats)
        choices = [p for p in presets if p[0] != last_name]
        name, maker = random.choice(choices)

        w = maker()
        world.set_weather(w)
        last_set_sig = weather_tuple(w)
        last_name = name

        hold = random.randint(min_hold_s, max_hold_s)
        print(f"✅ Set {name} for ~{hold}s")

        # check every 0.5s for override, but hold total 5–10s
        steps = int(hold / 0.5)
        for _ in range(steps):
            time.sleep(0.5)
            cur_sig = weather_tuple(world.get_weather())
            if not almost_equal(cur_sig, last_set_sig, tol=1e-2):
                print("🛑 Detected external weather change. Exiting daemon.")
                return

if __name__ == "__main__":
    main()
