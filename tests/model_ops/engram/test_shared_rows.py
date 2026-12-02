# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Rows one process holds for others (`host_memory.share_rows`), and an Engram
table that reaches its runtime through the model's load."""

import itertools
import pickle
import subprocess
import sys
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
import torch

from atom.model_ops.engram import host_memory, mapping
from atom.model_ops.engram.tables import HostEmbeddingTable


@pytest.fixture(autouse=True)
def _own_registries(monkeypatch):
    monkeypatch.setattr(host_memory, "_PAGE_RUNS", host_memory._PageRuns())
    monkeypatch.setattr(host_memory, "_SHARED", {})
    # registration through `torch.cuda.cudart` (scripted), not ROCr's lock
    monkeypatch.setattr(host_memory, "_device_lock", lambda: None)


class FakeCudart:
    def __init__(self, refuse=False):
        self.refuse, self.registered = refuse, []

    def cudaHostRegister(self, ptr, size, flags):
        if self.refuse:
            return 1
        self.registered.append((ptr, size))
        return 0

    def cudaHostUnregister(self, ptr):
        self.registered = [r for r in self.registered if r[0] != ptr]
        return 0


def rows_and_scales(n=300, dim=8):
    values = torch.arange(n * dim, dtype=torch.float32).view(n, dim)
    scales = (torch.arange(n * 2, dtype=torch.uint8) % 7 + 120).view(n, 2)
    return values, scales.view(torch.float8_e8m0fnu)


def bytes_of(t):
    return t.contiguous().view(-1).view(torch.uint8).clone()


def test_shared_rows_hold_what_they_were_given():
    values, scales = rows_and_scales()
    held = host_memory.share_rows([values, scales])
    assert [h.dtype for h in held] == [values.dtype, scales.dtype]
    assert torch.equal(held[0], values)
    assert torch.equal(bytes_of(held[1]), bytes_of(scales))
    handle, offset = host_memory.shared_rows(held[1])
    assert handle is host_memory.shared_rows(held[0])[0]
    # Each tensor starts on a page of the one layout.
    assert offset % host_memory._PAGE == 0 and offset >= values.numel() * 4
    assert host_memory.shared_rows(values) is None


def test_a_large_table_is_shared_in_a_segment_a_copy_thread(monkeypatch):
    monkeypatch.setattr(host_memory, "_BYTES_PER_THREAD", 1 << 12)
    monkeypatch.setattr(host_memory, "_CHUNK_BYTES", 1 << 12)
    monkeypatch.setattr(host_memory.os, "sched_getaffinity", lambda pid: set(range(8)))
    values = torch.randn(4096, 64)
    (held,) = host_memory.share_rows([values])
    handle, _ = host_memory.shared_rows(held)
    assert sum(fd >= 0 for _, fd in handle.owners) == 8
    assert torch.equal(held, values)


def test_another_mapping_reads_the_rows_and_what_is_written_after():
    values, scales = rows_and_scales()
    held = host_memory.share_rows([values, scales])
    handle, offset = host_memory.shared_rows(held[1])
    mapped = host_memory.map_rows(pickle.loads(pickle.dumps(handle)))
    assert mapped.data_ptr() != held[0].data_ptr()
    assert torch.equal(
        mapped[: values.numel() * 4].view(torch.float32), values.view(-1)
    )
    assert torch.equal(mapped[offset : offset + scales.numel()], bytes_of(scales))
    host_memory.copy_rows(held[0], values + 1)  # a `load`: in place
    assert torch.equal(
        mapped[: values.numel() * 4].view(torch.float32), (values + 1).view(-1)
    )


_HOLDER = """
import pickle, sys, torch
from atom.model_ops.engram import host_memory
values = torch.arange(2400, dtype=torch.float32).view(300, 8)
(held,) = host_memory.share_rows([values])
print(pickle.dumps(host_memory.shared_rows(held)[0]).hex(), flush=True)
sys.stdin.readline()
"""


def test_a_process_maps_anothers_rows_and_keeps_them_past_its_exit():
    values, _ = rows_and_scales()
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLDER],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    handle = pickle.loads(bytes.fromhex(holder.stdout.readline().strip()))
    mapped = host_memory.map_rows(handle)
    holder.communicate("\n")
    assert torch.equal(
        mapped[: values.numel() * 4].view(torch.float32), values.view(-1)
    )
    # Not from an owner that is gone, nor from another node or container.
    assert host_memory.map_rows(handle) is None
    elsewhere = host_memory.RowsHandle(("boot", 0), handle.owners, handle.bounds)
    assert host_memory.map_rows(elsewhere) is None


def test_shared_rows_are_page_locked_in_one_registration(monkeypatch):
    cudart = FakeCudart()
    monkeypatch.setattr(torch.cuda, "cudart", lambda: cudart)
    values, scales = rows_and_scales()
    held = host_memory.share_rows([values, scales])
    assert host_memory.lock_rows(held[1]) and host_memory.lock_rows(held[0])
    (run,) = cudart.registered
    assert run[0] == held[0].data_ptr() and run[1] % host_memory._PAGE == 0
    assert host_memory._PAGE_RUNS.containing(held[1].data_ptr()) is not None
    del held
    assert cudart.registered == [] and len(host_memory._PAGE_RUNS) == 0
    assert not host_memory.lock_rows(values)  # not shared rows


def test_a_read_only_mapping_reads_for_the_host_path():
    values, _ = rows_and_scales()
    (held,) = host_memory.share_rows([values])
    mapped = host_memory.map_rows(host_memory.shared_rows(held)[0], writable=False)
    assert torch.equal(
        mapped[: values.numel() * 4].view(torch.float32), values.view(-1)
    )


def table(n=300, dim=8):
    values, scales = rows_and_scales(n, dim)
    return HostEmbeddingTable(values.clone(), n, dim, scale=scales), values, scales


def test_a_table_keeps_only_its_rows_for_others_and_they_lock_where_they_are(
    monkeypatch,
):
    cudart = FakeCudart()
    monkeypatch.setattr(torch.cuda, "cudart", lambda: cudart)
    whole, values, scales = table()
    assert whole.hold_shared(100, 250)
    with pytest.raises(RuntimeError, match="no host gather"):
        whole.gather(np.array([0]))
    with pytest.raises(RuntimeError, match="enable_uva"):
        whole.registered_shard()
    # A server: the same rows through the handle, page-locked by itself.
    handle, offset = host_memory.shared_rows(whole._shard[1])
    mapped = host_memory.map_rows(handle)
    rows = mapped[: 150 * 8 * 4].view(torch.float32).view(150, 8)
    codes = mapped[offset : offset + 150 * 2].view(torch.float8_e8m0fnu).view(150, 2)
    served = HostEmbeddingTable(rows, 300, 8, scale=codes, row_start=100)
    assert served.enable_uva(100, 250) and len(cudart.registered) == 1
    weight, scale_bytes, lo, hi = served.registered_shard()
    assert (lo, hi) == (100, 250) and torch.equal(weight, values[100:250])
    assert torch.equal(scale_bytes.view(-1), bytes_of(scales[100:250]))
    with pytest.raises(RuntimeError, match="already holds"):
        served.enable_uva(0, 150)


def test_a_refused_lock_leaves_shared_rows_unbound(monkeypatch):
    monkeypatch.setattr(torch.cuda, "cudart", lambda: FakeCudart(refuse=True))
    whole, _, _ = table()
    whole.hold_shared(0, 300)
    assert whole.enable_uva(0, 300) is False


def test_another_checkpoint_is_written_over_the_held_rows(monkeypatch):
    monkeypatch.setattr(torch.cuda, "cudart", lambda: FakeCudart())
    whole, values, _ = table()
    whole.hold_shared(100, 250)
    where = whole._shard[0].data_ptr()
    whole.load(0, values * 2)
    assert whole._shard[0].data_ptr() == where
    assert torch.equal(whole._shard[0], values[100:250] * 2)
    # A whole table another process sent: two tensors over the one memory,
    # written once and still the whole table.
    sent, values, _ = table()
    sent.hold_shared(0, 300)
    sent._tensor = sent._shard[0][:]
    sent.load(0, values * 3)
    assert sent.whole and sent._tensor.data_ptr() == sent._shard[0].data_ptr()
    assert torch.equal(sent._shard[0], values * 3)


def test_rows_several_processes_load_are_held_once(tmp_path):
    values, scales = rows_and_scales()
    once = str(tmp_path / "rows")
    first = host_memory.share_rows([values, scales], once)
    # A peer that loaded the same rows gets the first one's, mapped.
    second = host_memory.share_rows([values + 1, scales], once)
    assert torch.equal(second[0], values)
    assert second[0].data_ptr() != first[0].data_ptr()
    handle = host_memory.shared_rows(first[1])[0]
    assert host_memory.shared_rows(second[1])[0] == handle
    host_memory.copy_rows(first[0], values + 2)
    assert torch.equal(second[0], values + 2)
    assert host_memory.rows_mapped(handle)
    del first, second
    assert not host_memory.rows_mapped(handle)
    # A first one that could hold none leaves its peers none either.
    (tmp_path / "none.owner").touch()
    (tmp_path / "none").write_bytes(pickle.dumps(None))
    assert host_memory.share_rows([values], str(tmp_path / "none")) is None


def test_a_table_not_held_is_replaced_whole():
    whole, values, scales = table()
    whole.load(0, values + 3)
    want = HostEmbeddingTable(values + 3, 300, 8, scale=scales).gather(np.array([5]))
    assert torch.equal(whole.gather(np.array([5])), want)


def engram_config(layers=(0, 2), n_heads=2, max_ngram=3, vocab=1024, head_dim=64):
    seen, totals = set(), []
    for _ in layers:
        total = 0
        for _ in range(2, max_ngram + 1):
            start = vocab - 1
            for _ in range(n_heads):
                prime = mapping._next_prime(start, seen)
                seen.add(prime)
                total, start = total + prime, prime
        totals.append(total)
    fields = {
        "engram_layer_ids": list(layers),
        "engram_num_embeddings": totals,
        "engram_max_ngram_size": max_ngram,
        "engram_vocab_size": vocab,
        "engram_n_heads": n_heads,
        "engram_head_dim": head_dim,
        "engram_pad_token_id": 0,
        "engram_compressed_vocab_size": 512,
    }
    return SimpleNamespace(**fields, to_dict=lambda: fields)


@pytest.mark.parametrize("shards", [1, 2, 3, 4])
def test_a_ranks_rows_are_its_whole_heads(shards):
    config = mapping.EngramConfig.from_hf(engram_config().to_dict())
    sizes = mapping.head_vocab_sizes(config)[2]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    covered = []
    for rank in range(shards):
        start, heads = mapping.shard_heads(config.num_hash_heads, shards, rank)
        lo, hi = mapping.shard_rows(sizes, start, heads)
        assert (lo, hi) == (offsets[start], offsets[start + heads])
        covered.append((lo, hi))
    assert covered[0][0] == 0 and covered[-1][1] == sizes.sum()
    assert all(a[1] == b[0] for a, b in itertools.pairwise(covered))


def make_embed(monkeypatch, rank=0, world=1, layer=2):
    pytest.importorskip("aiter")
    from atom.model_ops.engram.device import layer as engram_layer

    group = SimpleNamespace(rank_in_group=rank, world_size=world)
    monkeypatch.setattr(engram_layer, "get_tp_group", lambda: group)
    config = engram_config()
    embed = engram_layer.EngramEmbed(config, layer)
    n = embed.num_rows
    values = (torch.arange(n * 64, dtype=torch.int64) % 251).to(torch.uint8)
    values = values.view(torch.float8_e4m3fn).view(n, 64)
    scales = (torch.arange(n * 2, dtype=torch.int64) % 5 + 124).to(torch.uint8)
    return embed, values, scales.view(torch.float8_e8m0fnu).view(n, 2)


def load(model, tensors):
    """`tensors` through the loader, as a checkpoint's."""
    from atom.model_loader.loading_core import load_weights_into_model

    return load_weights_into_model(
        model=model,
        model_name_or_path="unused",
        hf_config=SimpleNamespace(num_hidden_layers=4),
        default_weight_loader=lambda param, w: param.data.copy_(w),
        fuse_shared_expert=lambda *a: False,
        is_rank0=lambda: True,
        weights_iterator=lambda path, disable_mmap, wants: (
            (name, t) for name, t in tensors.items() if wants(name)
        ),
    )


class _Model(torch.nn.Module):
    weights_mapping: ClassVar[dict] = {".scale": ".weight_scale_inv"}

    def __init__(self, embed):
        super().__init__()
        holder = torch.nn.Module()
        holder.engram = torch.nn.Module()
        holder.engram.embed = embed
        self.layers = torch.nn.ModuleList(
            [torch.nn.Module(), torch.nn.Module(), holder]
        )


def test_the_tables_rows_reach_the_table_through_the_loader(monkeypatch):
    embed, values, scales = make_embed(monkeypatch)
    names = ("layers.2.engram.embed.weight", "layers.2.engram.embed.scale")
    loaded = load(_Model(embed), dict(zip(names, (values, scales), strict=True)))
    assert {n.replace("scale", "weight_scale") for n in names} <= set(loaded)
    # Rowless parameters; the rows are the checkpoint's own, not a copy.
    assert embed.weight.numel() == 0 and embed.weight_scale.numel() == 0
    assert embed.table._tensor.data_ptr() == values.data_ptr()
    rows = np.array([0, 7, embed.num_rows - 1])
    want = HostEmbeddingTable(values, embed.num_rows, 64, scale=scales).gather(rows)
    assert torch.equal(embed.table.gather(rows), want)


def test_a_table_tensor_of_another_shape_is_refused(monkeypatch):
    embed, values, _ = make_embed(monkeypatch)
    with pytest.raises(ValueError, match="engram layer 2"):
        embed._load_rows(embed.weight, values[:-1])


def test_a_loading_process_holds_its_ranks_rows_for_the_others(monkeypatch):
    monkeypatch.setattr(torch.cuda, "cudart", lambda: FakeCudart())
    embed, values, scales = make_embed(monkeypatch, rank=1, world=2)
    embed._load_rows(embed.weight, values)
    embed._load_rows(embed.weight_scale, scales)
    lo, hi = embed.shard_rows()
    assert 0 < lo < hi == embed.num_rows
    embed.hold_shared()
    weight = embed.table._shard[0]
    assert host_memory.shared_rows(weight) is not None
    assert torch.equal(bytes_of(weight), bytes_of(values[lo:hi]))
    # Another checkpoint through the same loader: in place.
    where = weight.data_ptr()
    other = (values.view(torch.uint8) ^ 1).view(torch.float8_e4m3fn)
    embed._load_rows(embed.weight, other)
    assert embed.table._shard[0].data_ptr() == where
    assert torch.equal(bytes_of(weight), bytes_of(other[lo:hi]))


def test_a_whole_table_held_for_others_still_gathers_on_the_host():
    whole, values, _ = table()
    rows = np.array([3, 299])
    want = whole.gather(rows)
    assert whole.hold_shared(0, 300)
    assert torch.equal(whole.gather(rows), want)
    # Another checkpoint: in place, and the gather reads the held rows still.
    whole.load(0, values * 2)
    assert whole._tensor is whole._shard[0]
    assert torch.equal(whole._shard[0], values * 2)


def test_a_table_is_mapped_where_other_tensors_are_read_whole(tmp_path, monkeypatch):
    """ATOM_DISABLE_MMAP reads a shard's wanted tensors into memory; a table
    would be whole in every rank."""
    from safetensors.torch import save_file

    from atom.model_loader import weight_iterator

    monkeypatch.setattr(weight_iterator, "_MAPPED_FROM_BYTES", 1 << 16)
    table, small = torch.arange(1 << 15, dtype=torch.float32), torch.ones(8)
    path = str(tmp_path / "model.safetensors")
    save_file({"table": table, "small": small}, path)
    got = dict(weight_iterator._read_shard(path, None))
    assert torch.equal(got["table"], table) and torch.equal(got["small"], small)
    assert host_memory._file_mapped(got["table"].data_ptr(), table.numel() * 4)
    assert not host_memory._file_mapped(got["small"].data_ptr(), 32)
