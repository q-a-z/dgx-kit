# Not proven here: no live cluster and no real sysfs tree; these read a fixed inventory string in
# the shape `probe` returns one line per RDMA device.
"""RoCE inventory checks: a network restart must be diagnosable before a 235 s core transfer.

Flare discovers its rails itself (helios/src/execution/roce_fabric.rs): every device whose port 1
is ACTIVE and that holds a RoCEv2 IPv4 GID at the chosen index, sorted by name. A two-rank core
records how many rails it needs. When a restart leaves fewer active devices, or moves the fabric
subnets so that rail `h` on one rank has no partner on the other, Flare fails late with
"RoCE topology does not match the core's ranks" or "N of M RoCE rails have a link to rank X".
These checks turn that into a sentence before anything is transferred.
"""

import pytest

from dgxkit import cluster
from dgxkit.recipes import Recipe


def device(name, state, gids):
    """One `roce_dev` line as listed() parses it: gids is [(kind, gid), ...] by index."""
    return (name, state, gids)


ACTIVE_TWO_RAILS = [
    device("rocep1s0f0", "1: DOWN", [("IB/RoCE v1", "fe80::1"), ("RoCE v2", "fe80::1")]),
    device("rocep1s0f1", "4: ACTIVE", [("IB/RoCE v1", "fe80::2"), ("RoCE v2", "fe80::2"),
                                       ("IB/RoCE v1", "0000:0000:0000:0000:0000:ffff:c0a8:640b"),
                                       ("RoCE v2", "0000:0000:0000:0000:0000:ffff:c0a8:640b")]),
    device("roceP2p1s0f0", "1: DOWN", [("IB/RoCE v1", "fe80::3"), ("RoCE v2", "fe80::3")]),
    device("roceP2p1s0f1", "4: ACTIVE", [("IB/RoCE v1", "fe80::4"), ("RoCE v2", "fe80::4"),
                                         ("IB/RoCE v1", "0000:0000:0000:0000:0000:ffff:c0a8:650b"),
                                         ("RoCE v2", "0000:0000:0000:0000:0000:ffff:c0a8:650b")]),
]

PEER_TWO_RAILS = [
    device("rocep1s0f1", "4: ACTIVE", [("IB/RoCE v1", "fe80::2"), ("RoCE v2", "fe80::2"),
                                       ("IB/RoCE v1", "0000:0000:0000:0000:0000:ffff:c0a8:640a"),
                                       ("RoCE v2", "0000:0000:0000:0000:0000:ffff:c0a8:640a")]),
    device("roceP2p1s0f1", "4: ACTIVE", [("IB/RoCE v1", "fe80::4"), ("RoCE v2", "fe80::4"),
                                         ("IB/RoCE v1", "0000:0000:0000:0000:0000:ffff:c0a8:650a"),
                                         ("RoCE v2", "0000:0000:0000:0000:0000:ffff:c0a8:650a")]),
]


def test_active_rails_reports_state_and_rocev2_ipv4_addresses():
    """A rail is a device whose port is ACTIVE and that holds a RoCEv2 IPv4 GID.

    Flare sorts device names as Rust strings, which is byte order: 'P' (0x50) sorts before
    'p' (0x70), so roceP2p1s0f1 is rail 0. Its own log agrees: "rank 1 roceP2p1s0f1,rocep1s0f1".
    """
    rails = cluster.roce_rails(ACTIVE_TWO_RAILS)
    assert [r["device"] for r in rails] == ["roceP2p1s0f1", "rocep1s0f1"]
    assert [r["ipv4"] for r in rails] == ["192.168.101.11", "192.168.100.11"]
    assert all(r["gid_index"] == 3 for r in rails)


def test_two_active_rails_on_both_ranks_passes():
    checks = cluster.roce_checks(ACTIVE_TWO_RAILS, PEER_TWO_RAILS, required_rails=2)
    assert cluster.problems(checks) == []


def test_one_active_rail_after_a_restart_fails_before_the_core_transfer():
    """After a restart with one port down, a two-rail core cannot start: say so up front."""
    degraded = [d for d in ACTIVE_TWO_RAILS if d[0] != "roceP2p1s0f1"]
    checks = cluster.roce_checks(degraded, PEER_TWO_RAILS, required_rails=2)
    text = cluster.render(checks)
    assert "1 active" in text and "needs 2" in text
    assert cluster.problems(checks)


def test_a_moved_subnet_is_reported_as_a_missing_rail_link():
    """If the peer's second plane lands on another subnet, rail 1 has no partner."""
    moved = [d for d in PEER_TWO_RAILS if d[0] == "rocep1s0f1"]
    moved[0] = device("rocep1s0f1", "4: ACTIVE",
                      [("IB/RoCE v1", "fe80::2"), ("RoCE v2", "fe80::2"),
                       ("IB/RoCE v1", "0000:0000:0000:0000:0000:ffff:c0a8:660a"),
                       ("RoCE v2", "0000:0000:0000:0000:0000:ffff:c0a8:660a")])
    moved += [device("roceP2p1s0f1", "4: ACTIVE",
                     [("IB/RoCE v1", "fe80::4"), ("RoCE v2", "fe80::4"),
                      ("IB/RoCE v1", "0000:0000:0000:0000:0000:ffff:c0a8:650a"),
                      ("RoCE v2", "0000:0000:0000:0000:0000:ffff:c0a8:650a")])]
    checks = cluster.roce_checks(ACTIVE_TWO_RAILS, moved, required_rails=2)
    text = cluster.render(checks)
    assert "192.168.100" in text
    assert cluster.problems(checks)


def test_rail_order_is_stable_so_the_same_index_pairs_across_ranks():
    """Flare pairs rail h with rail h by sorted device name; the check must use the same order."""
    shuffled = list(reversed(ACTIVE_TWO_RAILS))
    assert [r["device"] for r in cluster.roce_rails(shuffled)] == ["roceP2p1s0f1", "rocep1s0f1"]
    # Sorting is by byte value, so an uppercase device name leads: state the rule once here.
    assert sorted(["rocep1s0f1", "roceP2p1s0f1"]) == ["roceP2p1s0f1", "rocep1s0f1"]


def test_flare_mounts_the_directory_that_actually_holds_the_core():
    """flare run reads the core file, so the container must see the path the recipe names.

    A core normally lives under ~/.cache/flare/cores, which is outside models_root; a symlink
    there does not help because the link target is not mounted. Mounting models_root alone made
    `flare run` fail with "cannot access core ...: No such file or directory".
    """
    from dgxkit.control import mounts
    import pathlib, tempfile
    recipe = Recipe(name="m", repo="org/M", engine="flare",
                    cluster={"workers": [], "head_ip": "10.0.0.1"})
    with tempfile.TemporaryDirectory() as tmp:  # mounts() adds a folder only for a real core file
        core = pathlib.Path(tmp) / "gb10-tp2-202611290820" / "model.safetensors"
        core.parent.mkdir(parents=True)
        core.write_bytes(b"x")
        recipe.path = str(core)
        out = mounts(recipe, "/home/q/models")
        assert any(str(core).startswith(target.rstrip("/") + "/") for target in out), \
            f"nothing in {sorted(out)} covers {core}"
        assert all(v["mode"] == "ro" for v in out.values())


def test_flare_peer_mounts_its_own_core_not_only_the_head_path():
    """A peer's core lives at a path of its own (its NFS mount); the head's path is not there.

    Rank one is given core_path, and on gx10-1 that path is the same core seen through
    /home/q/models/.nfs-gx10-2. Mounting only the head's path left the peer without its file, and
    flare failed with "Is a directory (os error 21)" before it could skip the transfer.
    """
    from dgxkit.control import mounts
    head_core = "/home/q/models/cores/models/m/gb10-tp2-202611290820/model.safetensors"
    peer_core = "/home/q/models/.nfs-gx10-2/cores/models/m/gb10-tp2-202611290820/model.safetensors"
    recipe = Recipe(name="m", repo="org/M", engine="flare", path=head_core,
                    cluster={"workers": [{"host": "q@peer", "ip": "10.0.0.2",
                                          "core_path": peer_core}],
                             "head_ip": "10.0.0.1"})
    out = mounts(recipe, "/home/q/models", core_path=peer_core)
    assert any(peer_core.startswith(target.rstrip("/") + "/") for target in out), \
        f"nothing in {sorted(out)} covers the peer core {peer_core}"
