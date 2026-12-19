"""Snapshot histories and isolate callback payloads without copying autograd graphs."""

from collections import defaultdict, deque
from copy import deepcopy
from functools import partial
from gc import get_referents
from types import FunctionType, MappingProxyType, ModuleType
from typing import Any

import torch

_ATOMIC_TYPES = (type(None), bool, int, float, complex, str, bytes)


def _copy_tensor(value: torch.Tensor, *, cpu: bool) -> torch.Tensor:
    detached = value.detach()
    return detached.to("cpu", copy=True) if cpu else detached.clone()


def _proxy_backing(view: MappingProxyType) -> Any:
    backing: Any = view
    while isinstance(backing, MappingProxyType):
        (backing,) = get_referents(backing)
    return backing


class _SnapshotMemo(dict[int, Any]):
    """Index special values up front, copying them only when the memo is read."""

    def __init__(self, payload: Any, *, cpu: bool) -> None:
        super().__init__()
        self._cpu = cpu
        self._special: dict[int, torch.Tensor | MappingProxyType | tuple] = {}
        self._index_special(payload)

    def _index_special(self, payload: Any) -> None:
        seen: set[int] = set()
        pending = [payload]
        while pending:
            value = pending.pop()
            value_type = type(value)
            if value_type in _ATOMIC_TYPES or isinstance(value, (type, FunctionType, ModuleType)):
                continue
            identity = id(value)
            if identity in seen:
                continue
            seen.add(identity)

            if isinstance(value, torch.Tensor):
                self._special[identity] = value
                continue
            if isinstance(value, MappingProxyType):
                self._special[identity] = value
                pending.append(_proxy_backing(value))
                continue

            if isinstance(value, dict):
                pending.extend(dict.__iter__(value))
                pending.extend(dict.values(value))
                if isinstance(value, defaultdict):
                    pending.append(value.default_factory)
            elif isinstance(value, list):
                pending.extend(list.__iter__(value))
            elif isinstance(value, tuple):
                if (
                    self._cpu
                    and value_type is not tuple
                    and (
                        value_type.__module__ == "torch.return_types"
                        or hasattr(value_type, "_fields")
                    )
                ):
                    self._special[identity] = value
                pending.extend(tuple.__iter__(value))
            elif isinstance(value, set):
                pending.extend(set.__iter__(value))
            elif isinstance(value, frozenset):
                pending.extend(frozenset.__iter__(value))
            elif isinstance(value, deque):
                pending.extend(deque.__iter__(value))
            elif isinstance(value, partial):
                pending.append(value.args)
                pending.append(value.keywords)

            if value_type in (dict, list, tuple, set, frozenset, deque):
                continue
            # Copy hooks may delegate nested copies. Index their stored state too,
            # without invoking the object's copy or state hooks.
            state = object.__getstate__(value)
            if isinstance(state, tuple):
                attributes, slots = state
                if attributes is not None:
                    pending.append(attributes)
                pending.extend(slots.values())
            elif state is not None:
                pending.append(state)

    def __contains__(self, identity: object, /) -> bool:
        return super().__contains__(identity) or identity in self._special

    def get(self, identity: int, default: Any = None, /) -> Any:
        # deepcopy uses get or membership/subscripting depending on Python version.
        return self[identity] if identity in self else default

    def __missing__(self, identity: int, /) -> Any:
        value = self._special[identity]
        if isinstance(value, MappingProxyType):
            return self._copy_proxy(identity, value)
        if isinstance(value, tuple):
            return self._copy_record(identity, value)
        copied = _copy_tensor(value, cpu=self._cpu)
        self[identity] = copied
        return copied

    def _copy_proxy(self, identity: int, view: MappingProxyType) -> MappingProxyType:
        backing = deepcopy(_proxy_backing(view), self)
        # The backing's copy may have already recreated this view through a cycle.
        if dict.__contains__(self, identity):
            return self[identity]
        copied = MappingProxyType(backing)
        self[identity] = copied
        return copied

    def _copy_record(self, identity: int, value: tuple) -> tuple:
        items = tuple(deepcopy(item, self) for item in tuple.__iter__(value))
        # Copying a mutable field may already have resolved a cycle to this record.
        if dict.__contains__(self, identity):
            return self[identity]

        record_type = type(value)
        if record_type.__module__ == "torch.return_types":
            copied = record_type(items)
        else:
            # Bypass user constructors while preserving the record's actual state.
            copied = tuple.__new__(record_type, items)
        self[identity] = copied
        state = object.__getstate__(value)
        if state is not None:
            object.__setattr__(copied, "__dict__", deepcopy(state, self))
        return copied


def _callback_snapshot(payload: Any) -> Any:
    return deepcopy(payload, _SnapshotMemo(payload, cpu=False))


def _cpu_snapshot(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return _copy_tensor(value, cpu=True)
    value_type = type(value)
    if value_type is list:
        return [_cpu_snapshot(item) for item in value]
    if value_type is dict:
        return {key: _cpu_snapshot(item) for key, item in value.items()}
    if value_type is tuple:
        return tuple(_cpu_snapshot(item) for item in value)
    if value_type in _ATOMIC_TYPES:
        return value
    return deepcopy(value, _SnapshotMemo(value, cpu=True))
