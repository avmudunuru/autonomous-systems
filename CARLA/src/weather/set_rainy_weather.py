#!/usr/bin/env python3

import carla

def main():
    client = carla.Client("localhost", 2000)
    client.set_timeout(10.0)

    world = client.get_world()

    rainy_weather = carla.WeatherParameters(
        cloudiness=70.0,
        precipitation=80.0,
        precipitation_deposits=80.0,
        wetness=90.0,
        fog_density=20.0,
        sun_altitude_angle=40.0
    )

    world.set_weather(rainy_weather)

    print("🌧️ Rainy weather applied successfully")

if __name__ == "__main__":
    main()
