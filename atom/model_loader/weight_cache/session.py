# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A server launch's side of the weight cache, in its main process: find the
daemon that serves the launch, or start or replace one. Once, and before any
rank process runs: the ranks only map what this found (client)."""

from __future__ import annotations

import contextlib
import copy
import os
import signal
import socket
import threading
import time
from typing import NamedTuple

from atom.model_loader.weight_cache.key import compute_key
from atom.model_loader.weight_cache.preload import (
    _detail,
    _fail,
    _hold_unused,
    _InUse,
    _spawn_daemon,
    gpu_identities,
    launch_ranks,
    _off as preload_off,
    launch_recorded,
    read_session,
    record_launch,
    stop_daemon,
    uncacheable,
    unsupported,
    vram_used,
    write_session,
)
from atom.model_loader.weight_cache.transport import (
    PROTOCOL,
    _recv,
    _send,
    daemon_alive,
    daemon_socket,
    daemon_state,
    gpu_path,
)
from atom.model_loader.weight_cache.values import _TAG, _Miss, logger
from atom.process_env import setup_api_server_launch
from atom.utils import envs, worker_process_name

# The launch's connection to its daemon's socket: open, the launch uses the
# daemon, from before its ranks take their weights.
_control: socket.socket | None = None
# The launch's ranks (_Rank), kept for serve_notices.
_mine: list = []
# Where the daemon says the launch before left the experts it moved
# (_Server._placement), for the launch's ranks.
_placement: dict = {}


class _Rank(NamedTuple):
    """One rank process of the launch, before it runs."""

    label: str
    path: str  # its GPU's name (gpu_path)
    gpu: str  # gpu_identity
    key: dict  # its cache key, as a daemon's main process has its ranks'


def _ranks(config) -> list[_Rank]:
    from atom.config import local_device_index

    gpus = gpu_identities()
    ranks = []
    # A copy: laying the ranks out is the engine's to do to the Config.
    for rank, cfg in launch_ranks(copy.deepcopy(config)):
        gpu = gpus[local_device_index(cfg, rank)]
        key = compute_key(cfg, rank)
        ranks.append(_Rank(worker_process_name(cfg, rank), gpu_path(gpu), gpu, key))
    return ranks


def _off(why: str) -> None:
    """This launch goes without the cache: the processes it starts from here on
    find no launch."""
    setup_api_server_launch(None)
    preload_off(why)


def open_session(config, model: str, kwargs: dict) -> None:
    """Called once by a launch's main process (ATOM_PRELOAD=1) with the
    launch's Config and the engine arguments it comes from (LLMEngine's),
    before its engines start. Raises when the daemon on the launch's GPUs
    would have to be replaced and other servers use it."""
    setup_api_server_launch(record_launch(model, kwargs))
    if not launch_recorded():
        return
    why = unsupported(config)
    if why:
        _off(f"the weight cache does not support {', '.join(why)}")
        return
    try:
        session = _find_or_start(_ranks(config))
    except _Miss as e:
        _off(str(e))
        return
    except _InUse:
        raise
    except Exception as e:  # noqa: BLE001 - the launch runs all the same
        _off(f"no weight cache daemon could be looked for or started ({e!r})")
        return
    try:
        write_session(session)
    except OSError as e:
        close_session()  # its ranks load from disk: no user of the daemon
        if session.get("started"):  # not beside the ranks' disk load
            with contextlib.suppress(ProcessLookupError):
                os.kill(session["pid"], signal.SIGTERM)
        _off(f"its ranks could not be told of the weight cache daemon ({e!r})")


def close_session() -> None:
    """The launch uses its daemon no more: its engines are closed, or its
    ranks load from disk."""
    global _control
    conn, _control = _control, None
    if conn is not None:
        with contextlib.suppress(OSError):
            conn.shutdown(socket.SHUT_RDWR)  # wakes the thread that listens
        conn.close()


def _find_or_start(ranks: list[_Rank]) -> dict:
    """The daemon the launch's ranks take their weights from (read_session).
    One on the launch's GPUs that does not serve it is stopped first. Raises
    _Miss: the launch loads from disk."""
    paths = [r.path for r in ranks]
    _mine[:] = ranks
    held = {p: daemon_state(p) or {} for p in paths if daemon_alive(p)}
    if held:
        daemons = {(s.get("daemon_pid"), s.get("socket")) for s in held.values()}
        pid, sock = next(iter(daemons))
        if len(daemons) > 1:
            pid, reasons = None, ["daemons of several launches hold its GPUs"]
        elif len(held) < len(paths):
            reasons = ["it holds only some of this launch's GPUs"]
        elif sock is None:
            reasons = ["another version of ATOM started it"]
        else:
            reasons = _attach(sock, ranks)
            if not reasons:
                log = next(iter(held.values())).get("log")
                return {
                    "socket": sock,
                    "pid": pid,
                    "log": log,
                    "paths": paths,
                    "placement": _placement,
                }
        logger.warning(
            f"{_TAG} stopping the weight cache daemon{f' (pid {pid})' if pid else ''}, "
            f"it cannot be used here:\n  {_detail(reasons)}"
        )
        _stop([r for r in ranks if r.path in held], held, reasons, pid)
    marked = next((m for m in map(uncacheable, (r.key for r in ranks)) if m), None)
    if marked is not None:
        raise _Miss(
            "a daemon found that this load leaves state the cache cannot share "
            "(python -m atom.model_loader.weight_cache stop forgets this):\n  "
            + _detail(marked)
        )
    started = _spawn_daemon()
    logger.info(
        f"{_TAG} started weight cache daemon pid {started['pid']} (log "
        f"{started['log']}); the ranks wait for it to load"
    )
    return {
        **started,
        "socket": daemon_socket(started["pid"]),
        "paths": paths,
        "started": True,
    }


def serve_notices(stop, use) -> None:
    """Called by the launch's main process once its engines serve: from here
    on it does what the daemon's `stop` and `load` ask of the servers that
    have its weights. ``stop(rewrite, why, undo=False)``: return once
    nothing of them runs on the weights, and nothing does until
    ``use(changed)`` (``changed``: they hold other values now); with ``why``
    every request they have ends first, told that; with ``undo`` what they
    did to the weights since their load is undone (returned, for a
    `restore`); raise if they cannot, or, with ``rewrite``, could not go on
    with other values."""
    session = read_session()
    if session is None:
        return  # the launch loaded from disk
    # The launch started the daemon: its ranks have its weights by now.
    if _control is None and _attach(session["socket"], _mine):
        return  # gone: its ranks loaded from disk
    try:
        stop(True, None)  # only asked whether it could: no request ends
        why = None
    except Exception as e:  # noqa: BLE001 - told to whoever asks for a load
        why = str(e) or repr(e)
    use(False)
    with contextlib.suppress(OSError):  # the daemon may have gone
        _send(_control, {"serves": True, "rewrite": why})
    threading.Thread(
        target=_listen, args=(_control, stop, use), name="weight-cache", daemon=True
    ).start()


def _held() -> dict | None:
    """This launch's session while it has its daemon's weights (None: not)."""
    session = read_session()
    return session if session and _control is not None else None


def _ask(session: dict, request: dict, timeout: float | None = 10) -> dict:
    """What the launch's own daemon answers: another one may hold its GPUs
    by now, and is not this launch's to change."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(30)
        sock.connect(session["socket"])
        sock.settimeout(timeout)
        _send(sock, {"v": PROTOCOL, **request})
        return _recv(sock)


def change_weights(
    cmd: str, model: str | None = None, said: dict | None = None
) -> list[str]:
    """Have this launch's daemon `stop` its weights, `load` the checkpoint at
    ``model`` into them, or `restore` them as their load left them (the API
    server's /model_weight routes): for every server that has them. Returns
    why it did not ([]: it did); ``said``: what else the daemon answered."""
    session = _held()
    if session is None:
        return ["this server's weights are not a weight cache daemon's (ATOM_PRELOAD)"]
    request = {"cmd": cmd, **({"model": model} if model else {})}
    try:
        reply = _ask(session, request, None)  # a load takes as long as loading
    except Exception as e:  # noqa: BLE001
        return [f"the daemon does not answer: {e!r}"]
    if said is not None:
        said.update(reply)
    return reply.get("why") or ([reply["error"]] if "error" in reply else [])


def weights_status() -> dict | None:
    """What this launch's daemon holds (``error``: it does not answer); None:
    the launch has no daemon's."""
    session = _held()
    if session is None:
        return None
    path = session["paths"][0]
    try:
        said = _ask(session, {"cmd": "ping"})
    except Exception as e:  # noqa: BLE001 - gone, e.g. stopped with --force
        return {"error": f"the daemon does not answer: {e!r}"}
    state = daemon_state(path) or {}
    return {
        "model_path": state.get("model"),
        "stopped": bool(said.get("stopped")),
        # A server could not go on with the weights as loaded and is stopped:
        # a load of that checkpoint has it try again.
        "server_not_resumed": bool(said.get("unfollowed")),
        "servers": said.get("clients", {}).get(os.path.basename(path), 0),
        "daemon_pid": state.get("daemon_pid"),
    }


# What a client whose request a stop ended is told.
_ENDED_BY_LOAD = "the server is loading other model weights, send the request again"
_ENDED_BY_STOP = "the server's model weights are stopped until others are loaded"


def _listen(conn: socket.socket, stop, use) -> None:
    """Do what the daemon tells this launch, and answer why it could not."""
    # Weights that changed, which its engines could not go on with: they are
    # told so again at the next `use`, whatever that one says.
    owed = stopped = False
    while True:
        try:
            told = _recv(conn, limit=1 << 20)
        except Exception:  # noqa: BLE001 - the daemon has gone
            if stopped and conn is _control:
                # Not resumed: a load may have written part of the weights.
                logger.error(
                    f"{_TAG} the weight cache daemon has gone while this server "
                    "was stopped: it serves nothing more, restart it"
                )
            return
        stops, undone = told["event"] != "use", None
        # The checkpoint a stop is for, or the one the weights now are.
        model = told.get("load" if stops else "model")
        if told["event"] == "stop":
            what = f"a load of {model} starts" if model else "the weights are stopped"
            logger.warning(
                f"{_TAG} {what}: this server ends the requests it has, and new "
                "ones wait until the weights are in use again"
            )
        try:
            if told["event"] == "undo":
                # A restore: held, with every request kept, and what its
                # engines did to the weights since their load undone.
                stopped = True
                undone = stop(False, None, True)
            elif stops:
                stopped = True  # until a `use` its engines follow
                stop(False, _ENDED_BY_LOAD if model else _ENDED_BY_STOP)
            else:
                owed = owed or told["changed"]
                use(owed)
                owed = stopped = False
            why = None
        except Exception as e:  # noqa: BLE001 - told to the daemon
            why = str(e) or repr(e)  # never empty: that reads as done
        if why:
            logger.error(
                f"{_TAG} this server could not {'stop' if stops else 'go on'}: {why}"
            )
        elif not stops:
            logger.info(
                f"{_TAG} this server goes on"
                f"{f' with the weights of {model}' if model else ''}"
            )
        with contextlib.suppress(OSError):
            _send(conn, {"why": why, "undone": undone})


def _attach(sock: str, ranks: list[_Rank]) -> list[str]:
    """Ask the daemon at ``sock`` whether it serves this launch, and stay
    connected if it does. Returns why it does not ([]: it does)."""
    global _control
    request = {
        "cmd": "attach",
        "v": PROTOCOL,
        "launch": envs.ATOM_PRELOAD_LAUNCH,
        "who": f"pid {os.getpid()}",
        "keys": {os.path.basename(r.path): r.key for r in ranks},
    }
    t0, said = time.monotonic(), False
    while True:
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            conn.settimeout(30)
            conn.connect(sock)
            _send(conn, request)
            reply = _recv(conn)
            conn.settimeout(None)
        except Exception as e:  # noqa: BLE001
            conn.close()
            return [f"it does not answer: {e!r}"]
        if reply.get("fits"):
            _control = conn
            _placement.clear()
            _placement.update(reply.get("placement") or {})
            return []
        conn.close()
        # Its ranks have not all taken their GPUs yet (they do in seconds), the
        # launch that had its weights is going (so are its ranks), or a load
        # is writing them (as long as a load takes).
        soon = reply.get("starting") or reply.get("leaving")
        wait = 900 if reply.get("changing") else 60 * bool(soon)
        if time.monotonic() - t0 >= wait:
            return reply.get("why") or [reply.get("error") or "it does not start"]
        if not said and (reply.get("changing") or reply.get("leaving")):
            what = "is loading" if reply.get("changing") else "has a launch that leaves"
            logger.info(f"{_TAG} the weight cache daemon {what}: waiting for it")
            said = True
        time.sleep(0.5)


def _stop(ranks: list[_Rank], held: dict, reasons: list[str], pid) -> None:
    """Stop what holds these GPUs and wait until their memory is free. Raises
    (_fail) when another launch's servers use it: they keep its weights in
    memory, so nothing else would fit."""
    holds = []
    try:
        for r in ranks:
            # Held: no server takes the weights between this and the stop.
            hold, why = _hold_unused(r.path)
            holds.append(hold)
            if why:
                why = [why, "it would need a restart, since it cannot be used here:"]
                raise _fail("the launch", why + reasons, pid)
        try:
            # Read before any stop: one stop takes a daemon off all its GPUs.
            used = [vram_used(r.gpu) for r in ranks]
            stopped = [stop_daemon(r.path) for r in ranks]
            if any(stopped):  # else none held them any more: nothing to wait for
                for r, used0 in zip(ranks, used):
                    _reclaim(r, held[r.path].get("bytes") or 0, used0)
        except Exception as e:  # noqa: BLE001 - it still holds the GPUs
            raise _fail(
                "the launch", [f"could not stop the daemon: {e}"], pid
            ) from None
    finally:
        for hold in holds:
            if hold is not None:
                hold.close()


def _reclaim(r: _Rank, size: int, used0: int | None) -> None:
    """Wait until a stopped daemon's memory on this GPU is free: the driver
    releases an exited process's device memory asynchronously, so a load
    that starts at once can still find the GPU full. ``size``: what it held
    (0: unknown, it was loading); ``used0``: in use there before the stop."""
    if used0 is None:
        return
    deadline = time.monotonic() + 120
    last, steady_since, fell = used0, time.monotonic(), False
    while time.monotonic() < deadline:
        used = vram_used(r.gpu)
        if used is None or (size and used <= used0 - 0.9 * size):
            return
        if used != last:
            fell = fell or used < used0
            last, steady_since = used, time.monotonic()
        elif not size and time.monotonic() - steady_since > (2 if fell else 10):
            return  # freed and settled, or nothing came free
        time.sleep(0.2)
    logger.warning(
        f"{_TAG} the stopped daemon's memory is still not free on {r.gpu} after 120s"
    )
