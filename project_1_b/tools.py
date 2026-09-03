"""Tools for the fridge management program."""


class Fridge:
    """
    Represent a simple fridge controller.

    Assumptions:
    - Temperature is given in Kelvin.
    - The desired fridge temperature is 277 K, approximately 4 degrees Celsius.
    - Power level 0 means no cooling is needed.
    - Power level 1 means low cooling.
    - Power level 2 means medium cooling.
    - Power level 3 means maximum cooling.
    - If the fridge door is open, maximum cooling is requested.
    """

    def __init__(self, temperature, door_open):
        """Initialize the fridge with temperature and door status."""
        self.temperature = temperature
        self.door_open = door_open

    def get_power_level(self):
        """Return the required power level from 0 to 3."""
        if self.door_open:
            return 3

        if self.temperature <= 277:
            return 0

        if self.temperature <= 279:
            return 1

        if self.temperature <= 281:
            return 2

        return 3

    def update_state(self, temperature, door_open):
        """Update the fridge temperature and door status."""
        self.temperature = temperature
        self.door_open = door_open


def total_power_usage(power_values):
    """
    Calculate the total power usage from instantaneous power values.

    Assumptions:
    - Each power value represents one equal time interval.
    - The total power usage is therefore calculated as the sum of all
      instantaneous power levels.
    """

    return sum(power_values)
