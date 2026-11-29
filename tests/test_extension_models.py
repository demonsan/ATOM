# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The model classes a plugin builds in place of ATOM's."""

import ast
import pathlib
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom import extensions
from atom.extensions import hooks, loader, models


class PluginModel(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config


@pytest.fixture(scope="module", autouse=True)
def kernel_imports():
    with atom_without_aiter():
        yield


@pytest.fixture
def model_setup():
    from atom.model_engine import model_setup

    return model_setup


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("ATOM_PLUGINS", raising=False)
    for module in (models, hooks, loader):
        module._reset_for_testing()
    yield
    for module in (models, hooks, loader):
        module._reset_for_testing()


def _config(arch="ToyForCausalLM", draft_arch=None):
    spec = (
        None
        if draft_arch is None
        else SimpleNamespace(
            draft_model_hf_config=SimpleNamespace(architectures=[draft_arch])
        )
    )
    return SimpleNamespace(
        hf_config=SimpleNamespace(architectures=[arch]),
        speculative_config=spec,
        torch_dtype=torch.float32,
        quant_config=SimpleNamespace(remap_layer_name=lambda *a, **k: None),
    )


QUALNAME = f"{PluginModel.__module__}.{PluginModel.__qualname__}"


# -- the registry ----------------------------------------------------------------


def test_nothing_registered_returns_the_default_itself():
    default = "atom.models.toy.ToyForCausalLM"
    assert models.resolve_model_class("ToyForCausalLM", default, _config()) is default
    assert models.resolve_draft_model_class("ToyMTP", default) is default
    assert models.model_classes_key(_config()) is None
    assert models.model_classes_key(_config(draft_arch="ToyMTP")) is None


@pytest.mark.parametrize("form", ["class", "name", "callable"])
def test_a_class_a_name_or_a_callable_is_a_registration(form):
    model = {
        "class": PluginModel,
        "name": QUALNAME,
        "callable": lambda config: PluginModel,
    }[form]
    models.add_model("ToyForCausalLM", model, owner="p")
    chosen = models.resolve_model_class("ToyForCausalLM", "default.Q", _config())
    assert chosen is PluginModel or chosen == QUALNAME
    assert models.resolve_model_class("Other", "default.Q", _config()) == "default.Q"
    assert models.model_classes_key(_config()) == {"target": QUALNAME}


def test_a_callable_decides_per_launch_and_none_means_atoms_own():
    seen = []

    def choose(config):
        seen.append(config)
        return PluginModel if getattr(config, "use_plugin", False) else None

    models.add_model("ToyForCausalLM", choose, owner="p")
    off, on = _config(), _config()
    on.use_plugin = True
    assert models.resolve_model_class("ToyForCausalLM", "d.Q", off) == "d.Q"
    assert models.resolve_model_class("ToyForCausalLM", "d.Q", on) is PluginModel
    assert models.model_classes_key(off) is None
    assert models.model_classes_key(on) == {"target": QUALNAME}
    assert seen[0] is off


def test_the_draft_model_has_its_own_table_and_key():
    models.add_draft_model("ToyMTP", PluginModel, owner="p")
    assert models.resolve_draft_model_class("ToyMTP", "d.Q", _config()) is PluginModel
    assert models.resolve_model_class("ToyMTP", "d.Q", _config()) == "d.Q"
    config = _config(draft_arch="ToyMTP")
    assert models.model_classes_key(config) == {"draft": QUALNAME}
    models.add_model("ToyForCausalLM", "x.Y", owner="p")
    assert models.model_classes_key(config) == {"target": "x.Y", "draft": QUALNAME}


def test_two_plugins_cannot_register_one_architecture():
    models.add_model("ToyForCausalLM", PluginModel, owner="a")
    models.add_model("ToyForCausalLM", PluginModel, owner="a")  # idempotent
    with pytest.raises(
        models.ModelRegistrationConflict, match="'ToyForCausalLM'.*a.*b"
    ):
        models.add_model("ToyForCausalLM", PluginModel, owner="b")
    with pytest.raises(models.ModelRegistrationConflict):
        models.add_model("ToyForCausalLM", "other.Q", owner="a")


@pytest.mark.parametrize("arch,model", [("", PluginModel), ("A", 3), (None, "x.Y")])
def test_a_bad_registration_is_refused(arch, model):
    with pytest.raises((ValueError, TypeError)):
        models.add_model(arch, model)


def test_a_plugin_that_fails_to_load_leaves_no_model(monkeypatch):
    def load(api):
        api.register_model("ToyForCausalLM", PluginModel)
        raise RuntimeError("boom")

    point = SimpleNamespace(name="bad", value="x:load", load=lambda: load, dist=None)
    monkeypatch.setattr(loader, "_entry_points", lambda: [point])
    monkeypatch.setenv("ATOM_PLUGINS", "bad")
    with pytest.raises(extensions.PluginLoadError):
        extensions.load_plugins()
    assert models.model_classes_key(_config()) is None


def test_a_plugin_registers_through_its_api(monkeypatch):
    def load(api):
        api.register_model("ToyForCausalLM", PluginModel)
        api.register_draft_model("ToyMTP", PluginModel)

    point = SimpleNamespace(name="p", value="x:load", load=lambda: load, dist=None)
    monkeypatch.setattr(loader, "_entry_points", lambda: [point])
    monkeypatch.setenv("ATOM_PLUGINS", "p")
    extensions.load_plugins("worker")
    assert models.model_classes_key(_config(draft_arch="ToyMTP")) == {
        "target": QUALNAME,
        "draft": QUALNAME,
    }
    with pytest.raises(models.ModelRegistrationConflict, match="p"):
        models.add_model("ToyForCausalLM", "x.Y", owner="q")


# -- get_model / build_model ------------------------------------------------------


def test_get_model_builds_atoms_own_class_when_nothing_is_registered(
    monkeypatch, model_setup
):
    monkeypatch.setattr(
        model_setup, "support_model_arch_dict", {"ToyForCausalLM": "d.Q"}
    )
    monkeypatch.setattr(model_setup, "resolve_obj_by_qualname", lambda name: name)
    got = []
    model_setup.get_model(_config(), "cpu", lambda config, cls, device: got.append(cls))
    assert got == ["d.Q"]


def test_get_model_builds_the_registered_class_after_its_event(
    monkeypatch, model_setup
):
    monkeypatch.setattr(
        model_setup, "support_model_arch_dict", {"ToyForCausalLM": "d.Q"}
    )
    monkeypatch.setattr(
        model_setup, "resolve_obj_by_qualname", lambda name: pytest.fail(name)
    )
    order = []
    hooks.on("pre_get_model", lambda config: order.append("pre_get_model"))
    hooks.on("pre_model_build", lambda config, cls: order.append(("build", cls)))
    models.add_model("ToyForCausalLM", PluginModel, owner="p")

    def load(config, cls, device):
        order.append("load")
        return model_setup.build_model(config, cls, torch.device("cpu"))

    model = model_setup.get_model(_config(), torch.device("cpu"), load)
    assert isinstance(model, PluginModel)
    assert order == ["pre_get_model", "load", ("build", PluginModel)]
    # Built again (a weight-cache client falling back to the disk): told again.
    model_setup.build_model(_config(), PluginModel, torch.device("cpu"))
    assert order[-1] == ("build", PluginModel) and len(order) == 4


def test_a_registered_name_is_imported_when_the_model_is_built(
    monkeypatch, model_setup
):
    monkeypatch.setattr(
        model_setup, "support_model_arch_dict", {"ToyForCausalLM": "d.Q"}
    )
    imported = []
    monkeypatch.setattr(
        model_setup,
        "resolve_obj_by_qualname",
        lambda n: imported.append(n) or PluginModel,
    )
    models.add_model("ToyForCausalLM", "plugin.pkg.Model", owner="p")
    got = []
    model_setup.get_model(_config(), "cpu", lambda c, cls, d: got.append(cls))
    assert imported == ["plugin.pkg.Model"] and got == [PluginModel]


def _calls(path, qualname, callee):
    root = pathlib.Path(extensions.__file__).resolve().parents[1]
    tree = ast.parse((root / path).read_text(encoding="utf-8"))
    cls, _, name = qualname.rpartition(".")
    scope = (
        next(n for n in ast.walk(tree) if getattr(n, "name", None) == cls)
        if cls
        else tree
    )
    func = next(
        n for n in ast.walk(scope) if isinstance(n, ast.FunctionDef) and n.name == name
    )
    return any(
        isinstance(n, ast.Call) and ast.unparse(n.func) == callee
        for n in ast.walk(func)
    )


def test_the_drafter_and_the_weight_cache_consult_the_registry():
    assert _calls(
        "spec_decode/drafter.py",
        "Drafter.__init__",
        "plugin_models.resolve_draft_model_class",
    )
    assert _calls(
        "model_loader/weight_cache/key.py",
        "compute_key",
        "plugin_models.model_classes_key",
    )
