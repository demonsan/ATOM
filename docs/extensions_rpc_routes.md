# Extension points: functions on the model runners, routes on the API server

## Functions on the model runners (`collective_rpc`)

`api.register_rpc("<plugin>.<function>", fn)`: `fn(runner, *args, **kwargs)` runs on
every model runner when `collective_rpc("<plugin>.<function>", ...)` is called (the
engine's `core_mgr.collective_rpc`, in DP-major then TP-rank order, one reply per
rank). The name is under the plugin's own namespace. A name with a dot is a
plugin's: the engine core processes load no plugin, so they forward it and the
worker answers with the usual error if it has no such function. The return
value is plain data, like every collective RPC reply. ATOM's own runner methods
stay open only through `COLLECTIVE_RPC_METHODS`. `get_worker_capabilities` lists the
registered names with the others.

## Routes on the API server

`api.mount_router(router, engine=False)` adds a FastAPI router in every API server
process (the one that owns the engine, and each front-end worker under
`--api-server-count > 1`); the handler reaches the engine through
`request.app.state.engine`. `engine=True` marks routes that need the engine core
manager (`engine.core_mgr`, for example `collective_rpc`): the process that owns
the engine answers them and a front-end worker relays the request, like ATOM's own
management routes. The API server workers load the plugins themselves
(`load_plugins("api_server")`).
