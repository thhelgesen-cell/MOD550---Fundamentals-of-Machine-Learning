"""Functions for processing lists and dictionaries """


def summarize_list_collection (list_collection):
    """Print each inner lits and returns the sum of all numerical values"""

    total = 0

    for number, inner_list in enumerate(list_collection, start=1):
        print(f"List {number} contains elements {inner_list}")

        for element in inner_list:
            if isinstance(element, (int, float)):
                total += element

    print(f"Total sum of numerical values: {total}")

    return total


def summarize_dict_collection(dict_collection):
    """Print each inner dictionary and return the sum of all numerical values."""

    total = 0

    for number, inner_dict in enumerate(dict_collection.values(), start=1):
        print(f"Dictionary {number} contains elements {inner_dict}")

        for value in inner_dict.values():
            if isinstance(value, (int, float)):
                total += value

    print(f"Total sum of numerical values: {total}")

    return total
