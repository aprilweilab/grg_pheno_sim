"""
This file contains some validity checks for datatypes.
"""

import operator
from typing import Any, Optional


def check_type(input: Any, id: str, data_type: Any):
    """
    This function checks if the input named `id` is of the required instance
    `data_type` and raises a type error with an associated message if not.

    """
    if isinstance(input, data_type):
        return input
    else:
        raise TypeError(f"{id} must be a {data_type} instance")


def check_int(input: Any, id: str, minimum: Optional[int] = None):
    """
    This function checks that the input is an integer and greater than the minimum.
    """
    try:
        input = operator.index(input)
    except TypeError:
        raise TypeError(f"{id} must be an integer") from None
    if minimum is not None and input < minimum:
        raise ValueError(
            f"{id} must be an integer not less " f"than {minimum}"
        ) from None
    return input
