# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Model classes a plugin builds in place of ATOM's.

``api.register_model(arch, model)`` makes the model of the HF architecture
``arch`` a plugin's, ``api.register_draft_model`` the draft model of a draft
architecture.
``model`` is a class, a qualified name (imported when the model is built), or a
callable ``fn(config) -> class | qualified name | None`` that decides per launch
(None: ATOM's own model). ATOM's own tables (``support_model_arch_dict``,
``support_draft_model_arch_dict``) are the default; with nothing registered
``resolve_*`` returns that default itself.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from atom.extensions import api_method, declare_event, register_owner_dropper

Model = type | str | Callable[[Any], "type | str | None"]

declare_event(
    "pre_get_model",
    "notify",
    "fn(config): the start of get_model, in a model runner and in a weight-cache "
    "rank (atom.extensions.role() says which), before the model class is chosen.",
)
declare_event(
    "pre_model_build",
    "notify",
    "fn(config, model_class): before every model construction (the target, the "
    "draft, and again when a weight-cache client falls back to the disk).",
)


class ModelRegistrationConflict(ValueError):
    """Two plugins registered the same architecture."""


_target: dict[str, tuple[str, Model]] = {}
_draft: dict[str, tuple[str, Model]] = {}


def _register(table: dict, kind: str, arch: str, model: Model, owner: str) -> None:
    if not isinstance(arch, str) or not arch:
        raise ValueError(f"{kind} architecture must be a non-empty string: {arch!r}")
    if not (isinstance(model, (type, str)) or callable(model)):
        raise TypeError(f"{kind} model for {arch!r} is not a class, name or callable")
    held = table.get(arch)
    if held is not None and (held[0] != owner or held[1] is not model):
        raise ModelRegistrationConflict(
            f"{kind} model for {arch!r} is registered by plugin "
            f"{held[0] or '?'}, and again by {owner or '?'}"
        )
    table[arch] = (owner, model)


def add_model(arch: str, model: Model, *, owner: str = "") -> None:
    """`ExtensionAPI.register_model` for code that has no plugin API object."""
    _register(_target, "model", arch, model, owner)


def add_draft_model(arch: str, model: Model, *, owner: str = "") -> None:
    _register(_draft, "draft model", arch, model, owner)


def drop_owner(owner: str) -> None:
    """Forget what ``owner`` registered (a plugin whose load failed)."""
    for table in (_target, _draft):
        for arch in [a for a, (o, _) in table.items() if o == owner]:
            del table[arch]


register_owner_dropper(drop_owner)


@api_method
def register_model(api, arch: str, model: Model) -> None:
    """Build ``model`` for the HF architecture ``arch`` (a class, a qualified
    name, or ``fn(config) -> class | name | None``; None: ATOM's own)."""
    _register(_target, "model", arch, model, api.name)


@api_method
def register_draft_model(api, arch: str, model: Model) -> None:
    """`register_model` for a draft architecture."""
    _register(_draft, "draft model", arch, model, api.name)


def _chosen(table: dict, arch: str | None, config: Any) -> type | str | None:
    entry = table.get(arch)
    if entry is None:
        return None
    model = entry[1]
    if isinstance(model, (type, str)):
        return model
    return model(config)


def resolve_model_class(arch: str, default: str, config: Any = None):
    """The model class (or qualified name) to build for ``arch``: a plugin's
    when one registered it and chooses it for ``config``, else ``default``."""
    chosen = _chosen(_target, arch, config)
    return default if chosen is None else chosen


def resolve_draft_model_class(arch: str, default: str, config: Any = None):
    """`resolve_model_class` for a draft architecture."""
    chosen = _chosen(_draft, arch, config)
    return default if chosen is None else chosen


def qualname_of(model: type | str) -> str:
    return (
        model if isinstance(model, str) else f"{model.__module__}.{model.__qualname__}"
    )


def _arch(hf_config: Any) -> str | None:
    architectures = getattr(hf_config, "architectures", None)
    return architectures[0] if architectures else None


def model_classes_key(config: Any) -> dict[str, str] | None:
    """For the weight-cache key: the qualified names of the plugin classes this
    launch builds (``{"target": ..., "draft": ...}``, only those a plugin
    supplies); None when ATOM builds its own. A daemon's weights are never
    mapped into another model class."""
    classes = {}
    target = _chosen(_target, _arch(getattr(config, "hf_config", None)), config)
    if target is not None:
        classes["target"] = qualname_of(target)
    spec = getattr(config, "speculative_config", None)
    draft = _chosen(_draft, _arch(getattr(spec, "draft_model_hf_config", None)), config)
    if draft is not None:
        classes["draft"] = qualname_of(draft)
    return classes or None


def _reset_for_testing() -> None:
    _target.clear()
    _draft.clear()
