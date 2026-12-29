#!/usr/bin/env python3

import carla

def main():
    client = carla.Client("localhost", 2000)
    client.set_timeout(10.0)

    world = client.get_world()

    cloudy_weather = carla.WeatherParameters(
        cloudiness=30.0,
        precipitation=0.0,
        precipitation_deposits=0.0,
        wetness=0.0,
        fog_density=30.0,
        sun_altitude_angle=40.0
    )

    world.set_weather(cloudy_weather)

    print(" Cloudy weather applied successfully")

if __name__ == "__main__":
    main()
