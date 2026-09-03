"""Main program for the fridge management simulation."""

import matplotlib.pyplot as plt
import numpy as np

from tools import Fridge, total_power_usage


def main():
    """Run the fridge management simulation."""

    np.random.seed(12)

    time = np.arange(0, 60, 1)

    temperatures = np.random.normal(
        loc=279,
        scale=2,
        size=len(time)
    )

    door_open = np.random.choice(
        [False, True],
        size=len(time),
        p=[0.9, 0.1]
    )

    power_values = []

    fridge = Fridge(temperatures[0], door_open[0])

    for temperature, door_status in zip(temperatures, door_open):
        fridge.update_state(temperature, door_status)
        power_values.append(fridge.get_power_level())

    power_values = np.array(power_values)

    cumulative_power = np.cumsum(power_values)

    total_power = total_power_usage(power_values)

    print(f"Total power used: {total_power}")

    plt.plot(time, power_values, label="Instantaneous power")
    plt.plot(time, cumulative_power, label="Cumulative power")

    plt.xlabel("Time")
    plt.ylabel("Power usage")
    plt.title("Fridge power usage over time")
    plt.legend()
    plt.grid()

    plt.show()


if __name__ == "__main__":
    main()
