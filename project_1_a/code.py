"""Runing example data (fridge) through the functions defined in tools.py."""


from tools import summarize_list_collection, summarize_dict_collection


fridge_lists = [
    [275, 276, "closed"],
    [278, 279, "open"],
    [276, 277, "closed"]
]


fridge_dicts = {
    "fridge_1": {
        "temp": 276,
        "power": 0,
        "status": "closed"
    },
    "fridge_2": {
        "temp": 279,
        "power": 3,
        "status": "open"
    },
    "fridge_3": {
        "temp": 277,
        "power": 1,
        "status": "closed"
    }
}


summarize_list_collection(fridge_lists)
summarize_dict_collection(fridge_dicts)
