"""Remember what was worked out from a recording, because most ways to make an instrument start with the same ones."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Callable, Hashable
from functools import wraps
from typing import TypeVar

import numpy as np

_Made = TypeVar("_Made")


def remembered(count: int) -> Callable[[Callable[..., _Made]], Callable[..., _Made]]:
    """For a function that takes a wave first and then things that can be hashed: keep its last `count` results."""
    def decorate(function: Callable[..., _Made]) -> Callable[..., _Made]:
        results: OrderedDict[tuple[Hashable, ...], _Made] = OrderedDict()

        @wraps(function)
        def remembering(wave: np.ndarray, *others: Hashable) -> _Made:
            key = hashlib.blake2b(np.ascontiguousarray(wave), digest_size=16).digest(), others
            if key in results:
                results.move_to_end(key)
                return results[key]
            made = function(wave, *others)
            if isinstance(made, np.ndarray):
                made.flags.writeable = False
            results[key] = made
            if len(results) > count:
                results.popitem(last=False)
            return made
        return remembering
    return decorate
