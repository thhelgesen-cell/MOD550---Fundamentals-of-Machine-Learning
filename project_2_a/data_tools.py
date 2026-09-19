import numpy as np

"""Creating synthetic data for a pump, with n =500 observations 
with the following features: 

(more to come here)"""


#må ha in en funksjon her

def generate_dataset(n=500):

    np.random.seed(12)


    operating_mode = np.random.choice(
    ["low_flow", "normal_flow", "high_flow"],
    size=n
    )

    flow_rate = np.random.normal(
        loc=100,
        scale=5,
        size=n
    )

    flow_rate[operating_mode == "low_flow"] -= 8
    flow_rate[operating_mode == "high_flow"] += 8


    vibration = np.random.lognormal(
        mean=1,
        sigma=0.5,
        size=n
    )


    suction_pressure = np.random.normal(
        loc=3.0,
        scale=0.05,
        size=n
    )


    discharge_pressure = 10 - 0.04 * (flow_rate - 100)


    bearing_temperature = np.random.normal(
        loc=65,
        scale=3,
        size=n
    )

    dataset = {
        "Operating mode": operating_mode,
        "Flow rate": flow_rate,
        "Vibration": vibration,
        "Suction pressure": suction_pressure,
        "Discharge pressure": discharge_pressure,
        "Bearing temperature": bearing_temperature
    }

    return dataset


dataset = generate_dataset()

print(dataset["Flow rate"][:5])

# %%
def data_integrity_check(dataset):
    """
    Checks ...
    
    Assumptions:
    ...
    
    Deliberately not checked:
    ...
    """

    report = {}

    # check 1
    expected_features = [
        "Operating mode",
        "Flow rate",
        "Vibration",
        "Suction pressure",
        "Discharge pressure",
        "Bearing temprature"
    ]

    all_features_present = all(
    feature in dataset for feature in expected_features
)
    # check 2
    # check 3
    # ...

    # print clear message

    #return report