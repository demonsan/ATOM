# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""FastAPI routers a plugin adds to the API server.

``register_router(router)`` (``api.mount_router``) is mounted on the server's
``app`` in every API server process: the one that owns the engine, and each
front-end worker under ``--api-server-count > 1``. The handler reaches the
engine through ``request.app.state.engine``.

``engine=True`` is for a route that reads or drives the engine (it needs the
engine core manager): with several API servers the process that owns the
engine answers it and a front-end worker relays the request, as for ATOM's own
management routes. A route that does not set it is answered where it arrives.
"""

from __future__ import annotations

from typing import Any

from atom.extensions import api_method, register_owner_dropper

_routers: list[tuple[str, Any, bool]] = []


def add_router(router: Any, *, engine: bool = False, owner: str = "") -> None:
    """`ExtensionAPI.mount_router` for code that has no plugin API object."""
    if not hasattr(router, "routes"):
        raise TypeError(f"not a FastAPI router: {router!r}")
    _routers.append((owner, router, bool(engine)))


def drop_owner(owner: str) -> None:
    _routers[:] = [r for r in _routers if r[0] != owner]


register_owner_dropper(drop_owner)


@api_method
def mount_router(api, router: Any, *, engine: bool = False) -> None:
    """Add a FastAPI router to every API server process (``engine=True``: the
    route needs the engine and is answered where it lives)."""
    add_router(router, engine=engine, owner=api.name)


def mount_routers(app: Any, engine_routes: set[str] | None = None) -> int:
    """Mount the registered routers on ``app`` (once each); add the paths of
    the engine routers to ``engine_routes``. Returns how many were mounted."""
    mounted = app.state.__dict__.setdefault("_extension_routers", set())
    count = 0
    for _owner, router, engine in _routers:
        if id(router) in mounted:
            continue
        app.include_router(router)
        mounted.add(id(router))
        count += 1
        if engine and engine_routes is not None:
            engine_routes.update(r.path for r in router.routes if hasattr(r, "path"))
    return count


def _reset_for_testing() -> None:
    _routers.clear()
