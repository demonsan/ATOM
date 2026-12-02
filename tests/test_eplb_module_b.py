# SPDX-License-Identifier: MIT
# Tests for atom/model_ops/eplb.py (Module-B manager only)

import types

import pytest
from import_guard import skip_if_dependency_missing

torch = pytest.importorskip("torch")

try:
    from atom.model_ops import eplb
except ImportError as _e:  # aiter/triton absent under bare non-GPU pytest
    skip_if_dependency_missing(_e, "requires full atom import env")


class _FakeTPGroup:
    def __init__(self, world_size: int = 1):
        self.world_size = world_size

    def all_reduce(self, tensor, ca_fp8_quant=False):  # pragma: no cover
        _ = ca_fp8_quant
        return tensor


def _init_monitor(monitor, *, num_layers=1, num_physical=2, device=None):
    if device is None:
        device = torch.device("cpu")
    monitor.initialize(num_layers=num_layers, num_physical=num_physical, device=device)
    return monitor


def _record_single_pass(monitor, *, counts):
    if monitor._cur_pass_count is None:
        _init_monitor(monitor, num_layers=1, num_physical=len(counts))
    monitor.on_forward_start()
    pairs = []
    for expert_id, num in enumerate(counts):
        pairs.extend([expert_id] * num)
    topk = torch.tensor(pairs, dtype=torch.int32).view(-1, 1)
    monitor.record(layer_id=0, topk_physical=topk, num_physical=len(counts))
    monitor.on_forward_end(is_dummy_run=False)


def _step(mgr):
    """Advance the manager one prefill step without torch.distributed.

    Drives the dp==migration-group path (a real runtime topology, e.g. DSv4-Pro
    DP=8/TP=1): the step gate then reuses the DP-provided prefill flag directly,
    so no collective is issued and these scheduler unit tests need no dist init.
    """
    mgr._dp_is_migration_group = True
    mgr.on_forward_pass_end(local_has_prefill=True, dp_any_has_prefill=True)


def _spy_rebalance(mgr, fired):
    """Replace the runtime rebalance with a 0-yield spy that records each fire.

    The scheduler drives `_execute_rebalance`, which yields-from
    `_execute_runtime_rebalance`. Recording a fire without yielding mirrors the
    real migration's synchronous, per-call behaviour and keeps the exact
    call-count semantics these scheduler tests assert -- without needing real
    `live_metadata` / EP MoE layers / weight movement.
    """

    def _fake():
        fired.append(1)
        return
        yield  # pragma: no cover - marks this a generator (never reached)

    mgr._execute_runtime_rebalance = _fake


def test_manager_steps_with_dummy_and_triggers_by_interval(monkeypatch):
    monkeypatch.setattr(eplb, "get_tp_group", lambda: _FakeTPGroup(world_size=1))

    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=2)
    # Make load imbalanced so balancedness < 0.8 and gate passes.
    _record_single_pass(monitor, counts=[4, 0])

    fired = []
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=8,
        rebalance_min_balancedness=0.8,
        rebalance_balancedness_agg="min",
    )
    _spy_rebalance(manager, fired)

    # vllm-style warm start: first window = interval//4 = 2, so the first LIVE
    # rebalance fires on call 3; steady state then uses the full interval (8).
    _step(manager)  # 1 (first window)
    _step(manager)  # 2 (first window)
    assert fired == []
    _step(manager)  # 3 -> first rebalance
    assert fired == [1]
    assert manager.rebalance_count == 1

    # Steady state: the next rebalance is a full interval (8 calls) later.
    for _ in range(7):
        _step(manager)
    assert fired == [1]
    _step(manager)  # 8th steady call -> fire
    assert fired == [1, 1]
    assert manager.rebalance_count == 2


def test_manager_balancedness_gate_skips_when_balanced(monkeypatch):
    monkeypatch.setattr(eplb, "get_tp_group", lambda: _FakeTPGroup(world_size=1))

    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    # Perfectly balanced.
    _record_single_pass(monitor, counts=[3, 3])

    fired = []
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=1,
        rebalance_min_balancedness=0.8,
        rebalance_balancedness_agg="min",
    )
    _spy_rebalance(manager, fired)
    # Per-GPU balancedness needs ep_size from the live placement; in this
    # manager-only unit test there is no model, so provide a minimal stub.
    # counts=[3,3] with ep_size=2 -> perg=[3,3] -> mean/max = 1.0.
    manager.live_metadata = types.SimpleNamespace(ep_size=2)
    _step(manager)  # consumes interval yield
    _step(manager)  # enters _rebalance, gate skips
    assert fired == []
    assert manager.rebalance_count == 0
    assert manager.last_balancedness == pytest.approx(1.0)


def test_manager_min_vs_mean_aggregation(monkeypatch):
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    # ep_size=2 -> each physical slot is one GPU; per-layer mean/max over GPUs:
    #   layer-0 [10,2] -> 6/10 = 0.6 ; layer-1 [6,6] -> 6/6 = 1.0
    #   => min=0.6, mean=0.8
    fake_load = torch.tensor([[10, 2], [6, 6]], dtype=torch.int32)
    monkeypatch.setattr(monitor, "dump_global_physical_load", lambda: fake_load)

    fired_min = []
    mgr_min = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=1,
        rebalance_min_balancedness=0.7,
        rebalance_balancedness_agg="min",
    )
    _spy_rebalance(mgr_min, fired_min)
    mgr_min.live_metadata = types.SimpleNamespace(ep_size=2)
    _step(mgr_min)
    _step(mgr_min)
    assert fired_min == [1]  # min=0.6 < 0.7 -> rebalance

    fired_mean = []
    mgr_mean = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=1,
        rebalance_min_balancedness=0.7,
        rebalance_balancedness_agg="mean",
    )
    _spy_rebalance(mgr_mean, fired_mean)
    mgr_mean.live_metadata = types.SimpleNamespace(ep_size=2)
    _step(mgr_mean)
    _step(mgr_mean)
    assert fired_mean == []  # mean=0.8 >= 0.7 -> skip


def test_manager_interval_must_cover_window():
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=4)
    with pytest.raises(AssertionError, match="rebalance_interval"):
        eplb.EPLBManager(
            enabled=True,
            monitor=monitor,
            rebalance_interval=3,
            rebalance_min_balancedness=0.8,
            rebalance_balancedness_agg="min",
        )


def test_manager_trigger_offline_rebalance(monkeypatch):
    # Offline trigger bypasses the interval schedule AND the balancedness gate.
    monkeypatch.setattr(eplb, "get_tp_group", lambda: _FakeTPGroup(world_size=1))
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    _record_single_pass(monitor, counts=[4, 0])

    fired = []
    mgr = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=100,  # would never fire periodically
        rebalance_min_balancedness=0.0,
        rebalance_balancedness_agg="min",
    )
    _spy_rebalance(mgr, fired)
    mgr.trigger_offline_rebalance(reason="test")
    assert fired == [1]
    assert mgr.rebalance_count == 1


def test_manager_stops_after_max_rebalances(monkeypatch):
    # ATOM_EPLB_MAX_REBALANCES=2: two periodic rebalances run, then the schedule
    # stops for good -- no more gate evaluations, no per-step prefill reduction.
    monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", "2")
    monkeypatch.setattr(eplb, "get_tp_group", lambda: _FakeTPGroup(world_size=1))
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=2)
    _record_single_pass(monitor, counts=[4, 0])

    fired = []
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=8,
        rebalance_min_balancedness=0.8,
        rebalance_balancedness_agg="min",
    )
    _spy_rebalance(manager, fired)

    for _ in range(3):  # first window (interval//4 = 2) + the first rebalance
        _step(manager)
    assert fired == [1]
    assert not manager.rebalancing_stopped
    for _ in range(8):  # one full interval -> the second rebalance, then stop
        _step(manager)
    assert fired == [1, 1]
    assert manager.rebalance_count == 2
    assert manager.rebalancing_stopped

    dumps = []
    monkeypatch.setattr(monitor, "dump_global_physical_load", lambda: dumps.append(1))
    for _ in range(100):
        _step(manager)
    assert fired == [1, 1]
    assert dumps == []

    def _no_reduce(*args, **kwargs):
        raise AssertionError("a stopped manager must not reduce the prefill flag")

    # With a migration group other than the DP group every step would otherwise
    # all_reduce the has-prefill flag.
    monkeypatch.setattr(torch.distributed, "all_reduce", _no_reduce)
    manager._dp_is_migration_group = False
    manager.on_forward_pass_end(local_has_prefill=True, dp_any_has_prefill=None)


def test_manager_max_rebalances_ignores_gate_skips(monkeypatch):
    # Only rebalances that actually run count toward the limit.
    monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", "1")
    monkeypatch.setattr(eplb, "get_tp_group", lambda: _FakeTPGroup(world_size=1))
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    _record_single_pass(monitor, counts=[3, 3])  # balanced -> the gate skips

    fired = []
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=1,
        rebalance_min_balancedness=0.8,
        rebalance_balancedness_agg="min",
    )
    _spy_rebalance(manager, fired)
    manager.live_metadata = types.SimpleNamespace(ep_size=2)
    for _ in range(10):
        _step(manager)
    assert fired == []
    assert manager.rebalance_count == 0
    assert not manager.rebalancing_stopped


@pytest.mark.parametrize("value", [None, "0", "-3"])
def test_manager_max_rebalances_unset_or_nonpositive_is_unlimited(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("ATOM_EPLB_MAX_REBALANCES", raising=False)
    else:
        monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", value)
    monkeypatch.setattr(eplb, "get_tp_group", lambda: _FakeTPGroup(world_size=1))
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    _record_single_pass(monitor, counts=[4, 0])

    fired = []
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=1,
        rebalance_min_balancedness=0.8,
        rebalance_balancedness_agg="min",
    )
    _spy_rebalance(manager, fired)
    for _ in range(21):  # first window (1) + 20 one-step intervals
        _step(manager)
    assert manager.max_rebalances == 0
    assert len(fired) == 20
    assert not manager.rebalancing_stopped


def test_with_eplb_forward_monitor_passthrough_when_disabled(monkeypatch):
    # When no manager is configured (EPLB off), the decorator is a transparent
    # pass-through and must not touch the monitor/scheduler.
    monkeypatch.setattr(eplb, "_MANAGER", None)

    @eplb.with_eplb_forward_monitor
    def _forward(self, batch):
        return 1

    assert _forward(object(), object()) == 1


def test_execute_rebalance_uses_default_stream_no_explicit_wait(monkeypatch):
    """Migration is enqueued on the default stream (same stream as the forward
    pass), so FIFO ordering holds without an explicit wait_stream/synchronize --
    aligned with SGLang/vllm. _execute_rebalance must never call wait_stream.
    """
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=1,
        rebalance_min_balancedness=0.8,
        rebalance_balancedness_agg="min",
    )

    def _fake():
        return
        yield  # pragma: no cover - marks this a generator

    manager._execute_runtime_rebalance = _fake

    waited = {"called": False}

    class _CurrentStream:
        def wait_stream(self, s):
            waited["called"] = True

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: _CurrentStream())

    for _ in manager._execute_rebalance():
        pass
    assert not waited["called"]


def test_execute_rebalance_drains_runtime_generator():
    """_execute_rebalance must yield-from the chunked runtime rebalance so a
    forward pass can run between migration chunks.
    """
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=1)
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=1,
        rebalance_min_balancedness=0.8,
        rebalance_balancedness_agg="min",
    )
    steps = []

    def _fake():
        steps.append("chunk0")
        yield
        steps.append("chunk1")

    manager._execute_runtime_rebalance = _fake

    gen = manager._execute_rebalance()
    next(gen)
    assert steps == ["chunk0"]
    with pytest.raises(StopIteration):
        next(gen)
    assert steps == ["chunk0", "chunk1"]


def test_a_reset_puts_the_placement_back_where_a_load_leaves_the_experts(monkeypatch):
    monkeypatch.setattr(eplb, "get_tp_group", lambda: _FakeTPGroup(world_size=1))
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=2)
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=8,
        rebalance_min_balancedness=0.8,
        rebalance_balancedness_agg="min",
    )
    shape = {
        "num_layers": 2,
        "num_logical_experts": 4,
        "num_physical_experts": 6,
        "ep_size": 2,
        "ep_rank": 0,
    }
    live = manager.live_metadata = eplb.ExpertLocationMetadata.from_trivial(**shape)
    monitor.initialize_for_metadata(live)
    maps = (
        "physical_to_logical_map",
        "logical_to_physical_map",
        "logical_replica_count",
        "logical_to_rank_dispatch_physical_map",
    )
    held = {name: getattr(live, name).data_ptr() for name in maps}
    # A rebalance moved experts, with load seen and another migration under way.
    for name in maps:
        getattr(live, name).copy_(getattr(live, name).flip(-1))
    monitor.on_forward_start()
    monitor._cur_pass_count.fill_(3)
    monitor.on_forward_end(is_dummy_run=False)
    gen = manager._gen
    manager._rebalance_count, manager._rebalancing_stopped = 2, True
    filled = []
    manager.fill_redundant = lambda: filled.append(1)

    manager.reset_placement()

    fresh = eplb.ExpertLocationMetadata.from_trivial(**shape)
    for name in maps:
        assert torch.equal(getattr(live, name), getattr(fresh, name))
        assert getattr(live, name).data_ptr() == held[name]  # graphs hold these
    assert monitor._filled == 0 and not monitor._expert_load_window.any()
    assert manager._gen is not gen and manager.rebalance_count == 0
    assert not manager.rebalancing_stopped
    assert filled == [1]  # the redundant slots are copied anew


class _Held:
    """What a weight cache daemon's side hears of the experts it holds
    (`weight_cache.client._Experts`)."""

    def __init__(self, placement=None):
        self.placement, self.said = placement or {}, []

    def moving(self, layers):
        self.said.append(("moving", sorted(layers)))

    def moved(self, layers, rows, initial=False):
        self.said.append(("moved", rows, initial))


_TRIVIAL, _ELSEWHERE = [0, 1, 2, 3, 0, 1], [0, 1, 2, 3, 3, 2]


def _placed_manager(monkeypatch, held=None):
    """A manager of two layers (4 experts in 6 slots) at the initial
    placement, and the layers it has migrated: (manager, migrated)."""
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=2)
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=8,
        rebalance_min_balancedness=0.8,
        rebalance_balancedness_agg="min",
    )
    manager.live_metadata = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=2,
        num_logical_experts=4,
        num_physical_experts=6,
        ep_size=2,
        ep_rank=0,
    )
    monitor.initialize_for_metadata(manager.live_metadata)
    manager._moe_layers, manager._ep_group = {0: "layer 0", 1: "layer 1"}, object()
    manager._held = held
    migrated = []

    def migrate(*, layer_ids, new_meta, live_meta, **_):
        migrated.append(list(layer_ids))
        live_meta.update(new_meta, layer_ids)

    monkeypatch.setattr(eplb, "migrate_and_commit_chunk", migrate)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.distributed, "barrier", lambda group=None: None)
    return manager, migrated


def test_a_restore_moves_the_experts_back_and_tells_the_daemon(monkeypatch):
    held = _Held()
    manager, migrated = _placed_manager(monkeypatch, held)
    # A rebalance had moved layer 1's experts, with another one under way.
    assert manager._adopt({1: _ELSEWHERE}) == {1}
    gen = manager._gen
    manager._rebalance_count, manager._rebalancing_stopped = 2, True

    undone = manager.restore_placement()

    # Only the layer that moved, by the migration a rebalance uses; the
    # daemon heard before and after, with where its experts are now.
    assert migrated == [[1]] and len(undone) == 1
    assert held.said == [("moving", [1]), ("moved", {1: _TRIVIAL}, False)]
    assert manager.live_metadata.physical_to_logical_map.tolist() == [_TRIVIAL] * 2
    assert manager._gen is not gen and manager.rebalance_count == 0
    assert not manager.rebalancing_stopped
    # Nothing moved since: nothing to undo.
    assert manager.restore_placement() == [] and migrated == [[1]]


def test_eplb_starts_from_where_the_launch_before_left_the_experts(monkeypatch):
    held = _Held({1: _ELSEWHERE})
    manager, migrated = _placed_manager(monkeypatch, held)
    kept = manager._adopt(held.placement)
    manager.fill_redundant([i for i in (0, 1) if i not in kept])
    live = manager.live_metadata
    assert live.physical_to_logical_map.tolist() == [_TRIVIAL, _ELSEWHERE]
    assert live.logical_replica_count.tolist() == [[2, 2, 1, 1], [1, 1, 2, 2]]
    assert live.logical_to_physical_map[1, 3].tolist() == [3, 4, -1]
    # Only the layer a load left gets its replicas filled, as loaded from here.
    assert migrated == [[0]]
    assert held.said == [("moving", [0]), ("moved", {0: _TRIVIAL}, True)]
    # A placement that lacks an expert is no placement of these weights.
    with pytest.raises(RuntimeError, match="restart the daemon"):
        manager._adopt({1: [0, 1, 2, 2, 2, 2]})
