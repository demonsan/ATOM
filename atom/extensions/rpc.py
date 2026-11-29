# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Functions a plugin runs on every model runner through ``collective_rpc``.

A plugin registers ``fn(runner, *args, **kwargs)`` under a dotted name, by
convention ``<plugin>.<function>``. The dotted names are the plugins'
namespace: ATOM's own runner methods have none, so one can never shadow the
other. ``collective_rpc("plugin.function", ...)`` forwards any dotted name to
the workers (the engine core processes load no plugin and so cannot check it);
a worker that has no such function answers with the usual error, like a typo in
a method name. Like every collective RPC reply, the return value must be plain
data.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from atom.extensions import api_method, register_owner_dropper
from atom.extensions.hooks import HookError

_functions: dict[str, tuple[str, Callable[..., Any]]] = {}


class RpcRegistrationConflict(ValueError):
    """Two plugins registered one RPC name."""


def is_plugin_rpc_name(name: Any) -> bool:
    """Whether ``name`` is in the plugins' namespace (it contains a dot)."""
    return isinstance(name, str) and "." in name.strip(".")


def add_rpc(name: str, fn: Callable[..., Any], *, owner: str = "") -> None:
    """`ExtensionAPI.register_rpc` for code that has no plugin API object."""
    if not is_plugin_rpc_name(name) or name != name.strip("."):
        raise ValueError(f"a plugin RPC name is dotted, <plugin>.<function>: {name!r}")
    if not callable(fn):
        raise TypeError(f"RPC function {name!r} is not callable: {fn!r}")
    held = _functions.get(name)
    if held is not None and (held[0] != owner or held[1] is not fn):
        raise RpcRegistrationConflict(
            f"RPC {name!r} is registered by plugin {held[0] or '?'}, "
            f"and again by {owner or '?'}"
        )
    _functions[name] = (owner, fn)


def drop_owner(owner: str) -> None:
    for name in [n for n, (o, _) in _functions.items() if o == owner]:
        del _functions[name]


register_owner_dropper(drop_owner)


@api_method
def register_rpc(api, name: str, fn: Callable[..., Any]) -> None:
    """Run ``fn(runner, *args, **kwargs)`` on every model runner when
    ``collective_rpc("<plugin>.<name>", ...)`` is called; ``name`` is
    ``"<this plugin>.<function>"``. The return value is plain data."""
    if not name.startswith(f"{api.name}."):
        raise ValueError(
            f"plugin {api.name!r} registers RPC names under its own "
            f"namespace, {api.name}.<function>: {name!r}"
        )
    add_rpc(name, fn, owner=api.name)


def rpc_function(name: str) -> Callable[..., Any] | None:
    """The registered function bound to nothing: call it as ``fn(runner, ...)``."""
    held = _functions.get(name)
    return None if held is None else held[1]


def rpc_names() -> tuple[str, ...]:
    return tuple(sorted(_functions))


def call_rpc(name: str, runner: Any, *args: Any, **kwargs: Any) -> Any:
    owner, fn = _functions[name]
    try:
        return fn(runner, *args, **kwargs)
    except HookError:
        raise
    except Exception as error:  # reported to the caller with the plugin named
        raise HookError(
            f"plugin {owner or '?'}: RPC {name!r} failed: {error!r}"
        ) from error


def _reset_for_testing() -> None:
    _functions.clear()
