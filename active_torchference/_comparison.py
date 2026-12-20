"""Type-sensitive equality for settings, checkpoints and scientific evidence."""

import math
from collections.abc import Iterator
from decimal import Decimal
from itertools import chain, islice, zip_longest
from typing import Any

import torch


def _finite_json_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number: {text}")
    return value


class _RecordedFloat(float):
    """A validation float that retains its JSON token for exact comparison."""

    __slots__ = ("token",)
    token: str

    def __new__(cls, token: str) -> "_RecordedFloat":
        value = super().__new__(cls, _finite_json_float(token))
        value.token = token
        return value


def _decimal_key(token: str) -> tuple[str, int]:
    mantissa, _, exponent_text = token.lower().partition("e")
    whole, _, fraction = mantissa.removeprefix("-").partition(".")
    digits = (whole + fraction).lstrip("0")
    if not digits:
        return "", 0
    coefficient = digits.rstrip("0")
    # Keep even extreme underflowing exponents exact, outside Decimal's scale range.
    exponent = int(Decimal(exponent_text)) if exponent_text else 0
    power = exponent + len(digits) - len(coefficient) - len(fraction)
    return ("-" + coefficient if mantissa.startswith("-") else coefficient), power


def _typed_mapping_key(key: Any) -> tuple[Any, ...]:
    if not isinstance(key, tuple):
        return type(key), key

    # Keep tuple arity and member types without nesting the signature itself.
    signature: list[Any] = [type(key), len(key)]
    stack = [iter(key)]
    while stack:
        for member in stack[-1]:
            signature.append(type(member))
            if isinstance(member, tuple):
                signature.append(len(member))
                stack.append(iter(member))
                break
            signature.append(member)
        else:
            stack.pop()
    return tuple(signature)


def _first_difference(left: Any, right: Any) -> str | None:
    """Return a JSON Pointer to an unequal value, or None for equality."""
    missing = object()

    def object_children(a: dict, b: dict) -> Iterator[tuple[Any, tuple[Any, Any]]]:
        if all(type(key) is str for key in chain(a, b)):
            for key in sorted(a.keys() | b.keys()):
                yield key, (a.get(key, missing), b.get(key, missing))
            return

        # A plain key union merges equal keys of different types, such as True and 1.
        entries = {_typed_mapping_key(key): (key, value, missing) for key, value in a.items()}
        for key, value in b.items():
            identity = _typed_mapping_key(key)
            if identity in entries:
                key, left_value, _ = entries[identity]
            else:
                left_value = missing
            entries[identity] = (key, left_value, value)
        for key, left_value, right_value in sorted(
            entries.values(), key=lambda entry: (str(entry[0]), type(entry[0]).__name__)
        ):
            yield key, (left_value, right_value)

    # Keep one child iterator per depth, not a frame for every sibling.
    stack: list[Iterator[tuple[Any, tuple[Any, Any]]]] = [iter(((None, (left, right)),))]
    path: list[Any] = [None]
    while stack:
        child = next(stack[-1], None)
        if child is None:
            stack.pop()
            path.pop()
            continue
        path[-1], (left, right) = child
        if isinstance(left, dict) and isinstance(right, dict):
            children = object_children(left, right)
        elif isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
            if not (
                left.shape == right.shape and left.dtype == right.dtype and torch.equal(left, right)
            ):
                break
            continue
        elif left is missing or right is missing or type(left) is not type(right):
            break
        elif isinstance(left, (list, tuple)):
            children = enumerate(zip_longest(left, right, fillvalue=missing))
        else:
            if isinstance(left, _RecordedFloat):
                equal = left == right and (
                    left.token == right.token
                    or _decimal_key(left.token) == _decimal_key(right.token)
                )
            else:
                equal = left == right
            if not equal:
                break
            continue
        stack.append(children)
        path.append(None)
    else:
        return None

    # Escape and join only the differing path; the synthetic root has no token.
    return "".join(
        f"/{str(token).replace('~', '~0').replace('/', '~1')}" for token in islice(path, 1, None)
    )
