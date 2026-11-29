# Extension point: model classes

`api.register_model(arch, model)` makes the model of HF architecture `arch` the
plugin's; `api.register_draft_model(arch, model)` the draft model of a draft
architecture. `model` is a class, a qualified name (imported when the model is
built), or `fn(config) -> class | name | None` deciding per launch (`None`:
ATOM's own model). Two plugins registering one architecture is an error
(`ModelRegistrationConflict`).

The tables `support_model_arch_dict` and `support_draft_model_arch_dict` stay the
default: with nothing registered `get_model` and `Drafter.__init__` resolve to
exactly the name they resolved before. Both consult the registry
(`atom.extensions.models.resolve_model_class` / `resolve_draft_model_class`), in
model runners and in weight-cache ranks alike.

The weight-cache key gains `model_classes` (the qualified names of the plugin classes
the launch builds) only when a plugin supplies one, so a daemon's weights are never
mapped into another class and the key of a launch without plugin classes is
unchanged.

Events (declared by `atom.extensions.models`):

| event | kind | reached | arguments |
| --- | --- | --- | --- |
| `pre_get_model` | notify | start of `get_model` (runner, weight-cache rank; `atom.extensions.role()` says which) | `config` |
| `pre_model_build` | notify | before every model construction (target, draft, a rebuild after a weight-cache fallback) | `config`, `model_class` |
