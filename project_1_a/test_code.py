"""Test the functions defined in tools.py."""

from tools import summarize_list_collection, summarize_dict_collection


def test_summarize_list_collection():
    """Test summarize_list_collection."""

    test_lists = [
        [1, 2],
        [3, "text"]
    ]

    expected_list_sum = 6

    list_result = summarize_list_collection(test_lists)

    assert list_result == expected_list_sum


def test_summarize_dict_collection():
    """Test summarize_dict_collection."""

    test_dicts = {
        "dict_1": {
            "a": 1,
            "b": 2
        },

        "dict_2": {
            "c": 3,
            "d": "text"
        }
    }

    expected_dict_sum = 6

    dict_result = summarize_dict_collection(test_dicts)

    assert dict_result == expected_dict_sum
