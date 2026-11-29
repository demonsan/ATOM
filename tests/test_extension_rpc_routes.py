# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Plugin functions run through collective_rpc, and plugin routers on the API server."""

import ast
import pathlib
from types import SimpleNamespace

import pytest

from atom import extensions
from atom.extensions import hooks, loader, routes, rpc

ROOT = pathlib.Path(extensions.__file__).resolve().parents[1]
MODULES = (hooks, loader, rpc, routes)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("ATOM_PLUGINS", raising=False)
    for module in MODULES:
        module._reset_for_testing()
    yield
    for module in MODULES:
        module._reset_for_testing()


# -- RPC ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,plugin",
    [
        ("p.status", True),
        ("a.b.c", True),
        ("status", False),
        (".x", False),
        ("x.", False),
        (7, False),
    ],
)
def test_a_dotted_name_is_in_the_plugins_namespace(name, plugin):
    assert rpc.is_plugin_rpc_name(name) is plugin


def test_a_registered_function_runs_with_the_runner_first():
    seen = []
    rpc.add_rpc(
        "p.status",
        lambda runner, *a, **k: seen.append((runner, a, k)) or "ok",
        owner="p",
    )
    assert rpc.rpc_function("p.status") is not None
    assert rpc.rpc_function("p.other") is None
    assert rpc.call_rpc("p.status", "runner", 1, key=2) == "ok"
    assert seen == [("runner", (1,), {"key": 2})]
    assert rpc.rpc_names() == ("p.status",)


def test_a_failing_function_is_reported_with_its_plugin():
    def broken(runner):
        raise RuntimeError("nope")

    rpc.add_rpc("p.broken", broken, owner="p")
    with pytest.raises(extensions.HookError, match="plugin p: RPC 'p.broken'.*nope"):
        rpc.call_rpc("p.broken", None)


def test_rpc_registration_is_checked():
    with pytest.raises(ValueError, match="dotted"):
        rpc.add_rpc("status", lambda r: None)
    with pytest.raises(TypeError):
        rpc.add_rpc("p.x", "not callable")
    fn = lambda runner: None
    rpc.add_rpc("p.x", fn, owner="p")
    rpc.add_rpc("p.x", fn, owner="p")  # idempotent
    with pytest.raises(rpc.RpcRegistrationConflict, match="p.*q"):
        rpc.add_rpc("p.x", fn, owner="q")


def test_a_plugin_registers_rpc_in_its_own_namespace(monkeypatch):
    def load(api):
        api.register_rpc("p.status", lambda runner: "up")
        with pytest.raises(ValueError, match="namespace"):
            api.register_rpc("other.status", lambda runner: "up")

    point = SimpleNamespace(name="p", value="x:load", load=lambda: load, dist=None)
    monkeypatch.setattr(loader, "_entry_points", lambda: [point])
    monkeypatch.setenv("ATOM_PLUGINS", "p")
    extensions.load_plugins("worker")
    assert rpc.call_rpc("p.status", None) == "up"


def test_a_failed_load_leaves_no_rpc_and_no_router(monkeypatch):
    def load(api):
        api.register_rpc("p.status", lambda runner: "up")
        api.mount_router(SimpleNamespace(routes=[]))
        raise RuntimeError("boom")

    point = SimpleNamespace(name="p", value="x:load", load=lambda: load, dist=None)
    monkeypatch.setattr(loader, "_entry_points", lambda: [point])
    monkeypatch.setenv("ATOM_PLUGINS", "p")
    with pytest.raises(extensions.PluginLoadError):
        extensions.load_plugins("worker")
    assert rpc.rpc_names() == () and routes._routers == []


def _method(path, qualname):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    cls, _, name = qualname.rpartition(".")
    scope = next(n for n in ast.walk(tree) if getattr(n, "name", None) == cls)
    return next(
        n for n in ast.walk(scope) if isinstance(n, ast.FunctionDef) and n.name == name
    )


def test_the_workers_and_the_manager_consult_the_plugin_names():
    worker = ast.unparse(
        _method("model_engine/async_proc.py", "AsyncIOProc._run_generic_rpc")
    )
    assert "rpc.is_plugin_rpc_name(func_name)" in worker
    assert "rpc.call_rpc" in worker
    manager = ast.unparse(
        _method("model_engine/async_proc.py", "AsyncIOProcManager._collective_rpc")
    )
    assert "rpc.is_plugin_rpc_name(func_name)" in manager


def test_a_native_method_name_still_goes_through_the_allowlist_alone():
    # The manager's check, as the code states it: a name without a dot is open
    # only if it is one of COLLECTIVE_RPC_METHODS.
    from atom.model_engine.collective_rpc import COLLECTIVE_RPC_METHODS

    assert all(not rpc.is_plugin_rpc_name(n) for n in COLLECTIVE_RPC_METHODS)


# -- routers -----------------------------------------------------------------------


def test_routers_are_mounted_once_per_app_and_engine_routes_are_listed():
    fastapi = pytest.importorskip("fastapi")
    plain, engine = fastapi.APIRouter(), fastapi.APIRouter(prefix="/plugin")

    @plain.get("/p/ping")
    async def ping():
        return "pong"

    @engine.get("/state")
    async def state(request: fastapi.Request):
        return request.app.state.engine

    routes.add_router(plain, owner="p")
    routes.add_router(engine, engine=True, owner="p")
    app = fastapi.FastAPI()
    paths = set()
    assert routes.mount_routers(app, paths) == 2
    assert routes.mount_routers(app, paths) == 0
    assert paths == {"/plugin/state"}
    assert {r.path for r in app.routes} >= {"/p/ping", "/plugin/state"}
    other = fastapi.FastAPI()
    assert routes.mount_routers(other) == 2  # another app gets them too

    from fastapi.testclient import TestClient

    app.state.engine = "the-engine"
    client = TestClient(app)
    assert client.get("/p/ping").json() == "pong"
    assert client.get("/plugin/state").json() == "the-engine"


def test_a_router_that_is_not_one_is_refused():
    with pytest.raises(TypeError):
        routes.add_router(object())


def test_nothing_is_mounted_without_a_plugin():
    fastapi = pytest.importorskip("fastapi")
    app = fastapi.FastAPI()
    before = len(app.routes)
    assert routes.mount_routers(app, set()) == 0 and len(app.routes) == before


def test_the_api_server_mounts_them_where_it_has_an_engine():
    source = (ROOT / "entrypoints/openai/api_server.py").read_text(encoding="utf-8")
    assert source.count("routes.mount_routers(app, _ENGINE_ROUTES)") == 2
    assert source.count("app.state.engine = engine") == 2
    assert 'extensions.load_plugins("api_server")' in source
