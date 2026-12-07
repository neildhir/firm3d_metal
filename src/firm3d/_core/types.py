# Copyright (c) HiddenSymmetries Development Team.
# Distributed under the terms of the MIT License

"""
This module contains small utility functions and classes.
"""

from collections.abc import Sequence  # , Any
from numbers import Integral, Real
import numpy as np
from numpy.typing import NDArray

RealArray = Sequence[Real] | NDArray[np.double]
IntArray = Sequence[Integral] | NDArray[np.int_]
StrArray = Sequence[str]
BoolArray = Sequence[bool] | NDArray[bool]
Key = Integral | str
