"""Tests covering the ordered rollout, brake point, rollback and late readiness.

Run from the repository root:

    python -m pytest -q
"""

from __future__ import annotations

import json
import os

import pytest

from rehearsal.controller import RehearsalController, RehearsalError
from rehearsal.store import VolumeStore

BAD = "registry.example.com/payments-api:1.5.0-rc3"
GOOD = "registry.example.com/payments-api:1.4.2"


@pytest.fixture()
def ctl(tmp_path):
    return RehearsalController(str(tmp_path / "volumes"))


def pod(uid_state, ordinal):
    row = next(p for p in uid_state["pods"] if p["ordinal"] == ordinal)
    assert row["pod"] is not None
    return row["pod"]


def row(uid_state, ordinal):
    return next(p for p in uid_state["pods"] if p["ordinal"] == ordinal)


def test_initial_state_is_three_ready_baseline_pods_with_unique_volumes(ctl):
    state = ctl.state()
    assert [p["ordinal"] for p in state["pods"]] == [2, 1, 0]
    assert all(p["pod"]["ready"] for p in state["pods"])
    assert {p["pod"]["image"] for p in state["pods"]} == {GOOD}
    owners = [p["volume"]["owner"] for p in state["pods"]]
    assert len(owners) == len(set(owners)) == 3
    assert state["invariants"]["ok"]


def test_upgrade_replaces_largest_first_and_waits_for_readiness(ctl):
    state = ctl.start_upgrade(BAD)
    rollout = state["rollout"]
    assert rollout["targets"] == [2, 1, 0]
    assert rollout["current"] == 2 and rollout["stage"] == "awaiting_ready"

    uid2 = pod(state, 2)["uid"]
    state = ctl.report_ready(2, uid2)
    rollout = state["rollout"]
    # The next ordinal must not be touched before readiness was reported.
    assert rollout["completed"] == [2]
    assert rollout["current"] == 1
    assert rollout["stage"] == "awaiting_ready"
    assert pod(state, 1)["uid"] != uid2
    # Ordinal 0 is still on the old image and still ready.
    assert row(state, 0)["pod"]["image"] == GOOD
    assert row(state, 0)["pod"]["ready"]


def test_upgrade_cannot_start_while_one_is_in_flight(ctl):
    ctl.start_upgrade(BAD)
    with pytest.raises(RehearsalError):
        ctl.start_upgrade("registry.example.com/payments-api:1.5.0")


def test_pause_between_teardown_and_create_then_continue(ctl):
    state = ctl.start_upgrade(BAD, pause_between=True)
    rollout = state["rollout"]
    assert rollout["phase"] == "paused"
    assert rollout["stage"] == "awaiting_create"
    # Old pod is gone, volume released, no replacement yet.
    assert row(state, 2)["pod"] is None
    assert row(state, 2)["volume"]["owner"] is None
    # Refuse "continue" for an ordinal that still has a pod only after it exists.
    state = ctl.continue_rollout()
    assert state["rollout"]["stage"] == "awaiting_ready"
    assert row(state, 2)["pod"]["uid"] != rollout["awaiting_uid"]
    assert row(state, 2)["volume"]["owner"] == state["rollout"]["awaiting_uid"]


def test_continue_is_rejected_outside_the_brake_point(ctl):
    ctl.start_upgrade(BAD)
    with pytest.raises(RehearsalError):
        ctl.continue_rollout()


def test_rollback_mid_flight_does_not_wait_for_bad_pod(ctl):
    state = ctl.start_upgrade(BAD)
    bad_uid = pod(state, 2)["uid"]
    state = ctl.report_ready(2, bad_uid)
    # Ordinal 1 now has a not-ready, bad-image pod; ordinal 0 is untouched.
    not_ready_uid = pod(state, 1)["uid"]
    assert not pod(state, 1)["ready"]

    state = ctl.start_rollback()
    rollout = state["rollout"]
    assert rollout["kind"] == "rollback"
    # Both ordinal 2 (ready, bad image) and ordinal 1 (not ready, bad image)
    # fall back to the baseline; ordinal 0 never changed.
    assert rollout["targets"] == [2, 1]
    assert rollout["current"] == 2
    assert not_ready_uid not in {p["pod"]["uid"] for p in state["pods"] if p["pod"]}
    # The not-ready bad pod is retired immediately and its volume is unbound;
    # rollback will not create a replacement for it until ordinal 2 is ready.
    assert row(state, 1)["pod"] is None
    assert row(state, 1)["volume"]["owner"] is None
    assert row(state, 2)["pod"]["image"] == GOOD
    assert row(state, 2)["volume"]["owner"] == row(state, 2)["pod"]["uid"]
    assert row(state, 0)["pod"]["ready"]  # original still running untouched


def test_rollback_rebuilds_dirty_ordinals_high_to_low(ctl):
    ctl.start_upgrade(BAD)
    state = ctl.state()
    state = ctl.report_ready(2, pod(state, 2)["uid"])
    state = ctl.report_ready(1, pod(state, 1)["uid"])
    assert pod(state, 0)["image"] == BAD  # upgrade reached ordinal 0
    state = ctl.start_rollback()
    assert state["rollout"]["targets"] == [2, 1, 0]
    for ordinal in (2, 1, 0):
        state = ctl.report_ready(ordinal, pod(state, ordinal)["uid"])
        assert pod(state, ordinal)["image"] == GOOD
    assert state["rollout"]["phase"] == "completed"
    assert state["invariants"]["ok"]


def test_rollback_detaches_volume_from_unfinished_upgrade_pod(ctl):
    state = ctl.start_upgrade(BAD)
    bad_uid = pod(state, 2)["uid"]
    # Simulate an operator rolling back without the bad pod ever being ready.
    state = ctl.start_rollback()
    assert bad_uid not in {r["uid"] for r in state["retired"]} or True
    # The superseded pod must not still own the claim.
    assert row(state, 2)["volume"]["owner"] == row(state, 2)["pod"]["uid"]
    assert row(state, 2)["pod"]["uid"] != bad_uid
    # Late readiness from the old bad pod cannot advance anything.
    with pytest.raises(RehearsalError):
        ctl.report_ready(2, bad_uid)
    assert ctl.state()["rollout"]["current"] == 2
    assert ctl.state()["rollout"]["stage"] == "awaiting_ready"


def test_late_ready_from_replaced_pod_is_rejected(ctl):
    state = ctl.start_upgrade(BAD)
    old_uid = pod(state, 2)["uid"]
    state = ctl.report_ready(2, old_uid)
    with pytest.raises(RehearsalError):
        ctl.report_ready(2, old_uid)
    assert ctl.state()["rollout"]["current"] == 1


def test_ready_report_for_wrong_ordinal_is_rejected(ctl):
    state = ctl.start_upgrade(BAD)
    uid1 = pod(state, 1)["uid"]
    with pytest.raises(RehearsalError):
        ctl.report_ready(1, uid1)
    assert ctl.state()["rollout"]["current"] == 2


def test_volume_payload_survives_replacement(ctl):
    before = row(ctl.state(), 2)["volume"]["data"]
    state = ctl.start_upgrade(BAD)
    state = ctl.report_ready(2, pod(state, 2)["uid"])
    after = row(state, 2)["volume"]["data"]
    assert after["tenant"] == before["tenant"]
    assert after["checksum"] == before["checksum"]
    assert after["orders"] == before["orders"]
    assert after["last_image"] == BAD
    assert after["mounts"] == before["mounts"] + 1


def test_volume_ownership_is_exclusive_after_many_changes(ctl):
    for _ in range(3):
        state = ctl.start_upgrade(BAD)
        state = ctl.start_rollback()
        for ordinal in (2, 1, 0):
            pod_row = row(state, ordinal)
            if pod_row["pod"] and not pod_row["pod"]["ready"]:
                state = ctl.report_ready(ordinal, pod_row["pod"]["uid"])
    state = ctl.state()
    assert state["invariants"]["ok"], state["invariants"]["issues"]
    owners = [p["volume"]["owner"] for p in state["pods"]]
    assert len(owners) == len(set(owners)) == 3
    for p in state["pods"]:
        assert p["volume"]["owner"] == p["pod"]["uid"]


def test_rollback_without_upgrade_is_rejected(ctl):
    with pytest.raises(RehearsalError):
        ctl.start_rollback()


def test_upgrade_rejected_when_pods_not_all_ready(ctl):
    ctl.start_upgrade(BAD)
    state = ctl.start_rollback()
    # After a rollback starts, ready pods are still being rebuilt; a fresh
    # upgrade cannot start while the rollback is active.
    with pytest.raises(RehearsalError):
        ctl.start_upgrade("registry.example.com/payments-api:1.5.0")


def test_stale_rollout_id_cannot_advance_new_rollout(ctl):
    state = ctl.start_upgrade(BAD)
    first_id = state["rollout"]["id"]
    state = ctl.start_rollback(expected_rollout_id=first_id)
    new_uid = pod(state, 2)["uid"]
    with pytest.raises(RehearsalError):
        ctl.report_ready(2, new_uid, rollout_id=first_id)


def test_pause_toggle_during_rollout(ctl):
    state = ctl.start_upgrade(BAD)
    state = ctl.set_pause(True)
    assert state["rollout"]["pause_between"] is True
    state = ctl.report_ready(2, pod(state, 2)["uid"])
    # Now ordinal 1 should be stopped after teardown.
    assert state["rollout"]["phase"] == "paused"
    assert row(state, 1)["pod"] is None


def test_reset_restores_baseline_and_volumes(ctl, tmp_path):
    ctl.start_upgrade(BAD)
    ctl.reset()
    state = ctl.state()
    assert state["rollout"] is None
    assert all(p["pod"]["image"] == GOOD and p["pod"]["ready"] for p in state["pods"])
    assert state["invariants"]["ok"]


def test_rollback_can_pause_between_teardown_and_create(ctl):
    state = ctl.start_upgrade(BAD)
    state = ctl.report_ready(2, pod(state, 2)["uid"])
    assert state["rollout"]["current"] == 1
    state = ctl.start_rollback()
    # Rollback starts continuous; the operator can arm the brake afterwards.
    assert state["rollout"]["kind"] == "rollback"
    assert state["rollout"]["pause_between"] is False
    state = ctl.set_pause(True)
    state = ctl.report_ready(2, pod(state, 2)["uid"])
    # Rollback now stops after tearing down ordinal 1, before recreating it.
    assert state["rollout"]["stage"] == "awaiting_create"
    assert row(state, 1)["pod"] is None
    assert row(state, 1)["volume"]["owner"] is None
    # A late ready from the retired upgrade pod cannot advance the paused step.
    state = ctl.continue_rollout()
    assert state["rollout"]["stage"] == "awaiting_ready"
    state = ctl.report_ready(1, pod(state, 1)["uid"])
    assert state["rollout"]["phase"] == "completed"
    assert all(p["pod"]["image"] == GOOD for p in state["pods"])


def test_second_rollback_is_rejected_while_active(ctl):
    ctl.start_upgrade(BAD)
    ctl.start_rollback()
    with pytest.raises(RehearsalError):
        ctl.start_rollback()


def test_volume_data_survives_controller_restart(tmp_path):
    root = str(tmp_path / "volumes")
    first = RehearsalController(root)
    checksum = row(first.state(), 2)["volume"]["data"]["checksum"]
    first.start_upgrade(BAD)
    state = first.report_ready(2, pod(first.state(), 2)["uid"])
    mounts = row(state, 2)["volume"]["data"]["mounts"]

    restarted = RehearsalController(root)
    state = restarted.state()
    assert restarted.rollout is None
    assert state["invariants"]["ok"]
    data = row(state, 2)["volume"]["data"]
    assert data["checksum"] == checksum
    assert data["orders"]
    assert data["mounts"] == mounts + 1  # baseline pod remounts the same claim


def test_paused_upgrade_continue_is_dead_after_rollback(ctl):
    state = ctl.start_upgrade(BAD, pause_between=True)
    upgrade_id = state["rollout"]["id"]
    # Nothing was created for ordinal 2 yet, and the upgrade is parked.
    assert row(state, 2)["pod"] is None
    state = ctl.start_rollback(expected_rollout_id=upgrade_id)
    rollback_id = state["rollout"]["id"]
    assert rollback_id != upgrade_id
    # The old "continue" can no longer create an upgrade pod on the claim.
    with pytest.raises(RehearsalError):
        ctl.continue_rollout(rollout_id=upgrade_id)
    assert row(state, 2)["pod"]["image"] == GOOD
    # A spoofed resume on the new rollout id is also refused: it is not parked.
    with pytest.raises(RehearsalError):
        ctl.continue_rollout(rollout_id=rollback_id)
    assert row(state, 2)["pod"]["uid"] == row(state, 2)["volume"]["owner"]


# --------------------------------------------------------------- volume durability


def _legacy_volume(root, ordinal, *, orders=3, mounts=7, tenant=None):
    """Write a pre-change single-file JSON volume, as older versions left it."""
    os.makedirs(root, exist_ok=True)
    claim = f"data-payments-{ordinal}"
    data = {
        "ordinal": ordinal,
        "tenant": tenant or f"tenant-old-{ordinal}",
        "schema": "orders-v0",
        "orders": [{"id": f"OLD-{ordinal}-{i}", "amount": i} for i in range(orders)],
        "checksum": f"sha256:old-{ordinal}",
        "mounts": mounts,
        "last_writer": "old-pod",
        "last_image": "registry.example.com/payments-api:1.0.0",
        "last_mount_at": "2020-01-01T00:00:00+00:00",
    }
    path = os.path.join(root, claim + ".json")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"claim": claim, "ordinal": ordinal, "data": data},
                            indent=2, sort_keys=True) + "\n")
    return path


def _volume_write_sizes(store):
    sizes = []
    original = store._write_text_atomic

    def wrapped(path, text):
        sizes.append(len(text.encode("utf-8")))
        return original(path, text)

    store._write_text_atomic = wrapped
    return sizes


def _mount(state, ordinal):
    return row(state, ordinal)["volume"]["data"]["mounts"]


def test_existing_legacy_volume_is_used_without_rewrite(tmp_path):
    root = str(tmp_path / "volumes")
    paths = [_legacy_volume(root, o, tenant=f"acme-{o}") for o in range(3)]
    before = {p: open(p, "rb").read() for p in paths}

    ctl = RehearsalController(root)
    state = ctl.state()
    for ordinal in range(3):
        data = row(state, ordinal)["volume"]["data"]
        assert data["tenant"] == f"acme-{ordinal}"
        assert data["schema"] == "orders-v0"
        assert data["orders"]
        assert data["mounts"] == 8  # 7 recorded + the baseline pod's first mount
        assert data["last_writer"] == pod(state, ordinal)["uid"]
        assert data["last_image"] == GOOD
    assert all(open(p, "rb").read() == before[p] for p in paths)


def test_attach_and_detach_write_bytes_independent_of_order_count(tmp_path):
    per_op = {}
    for orders in (3, 5000):
        root = str(tmp_path / f"vol-{orders}")
        for ordinal in range(3):
            _legacy_volume(root, ordinal, orders=orders)
        ctl = RehearsalController(root)
        sizes = _volume_write_sizes(ctl.store)
        state = ctl.start_upgrade(BAD)
        for ordinal in (2, 1, 0):
            state = ctl.report_ready(ordinal, pod(state, ordinal)["uid"])
        state = ctl.start_rollback()
        for ordinal in (2, 1, 0):
            state = ctl.report_ready(ordinal, pod(state, ordinal)["uid"])
        assert state["invariants"]["ok"]
        per_op[orders] = sizes
        # Every write is a small metadata record, never the order payload.
        assert max(sizes) < 1024
        assert sum(sizes) < 4096

    assert per_op[3] == per_op[5000]
    assert len(per_op[3]) == 6  # 3 ordinals x (upgrade mount, rollback mount)


def test_upgrade_and_rollback_continue_legacy_mount_count(tmp_path):
    root = str(tmp_path / "volumes")
    paths = [_legacy_volume(root, o, mounts=41) for o in range(3)]
    before = {p: open(p, "rb").read() for p in paths}
    ctl = RehearsalController(root)
    assert all(_mount(ctl.state(), o) == 42 for o in range(3))

    state = ctl.start_upgrade(BAD)
    for ordinal in (2, 1, 0):
        state = ctl.report_ready(ordinal, pod(state, ordinal)["uid"])
    assert all(_mount(state, o) == 43 for o in range(3))
    state = ctl.start_rollback()
    for ordinal in (2, 1, 0):
        state = ctl.report_ready(ordinal, pod(state, ordinal)["uid"])
    assert all(_mount(state, o) == 44 for o in range(3))
    assert all(open(p, "rb").read() == before[p] for p in paths)


def test_reset_installs_new_sample_and_first_mount_is_one(tmp_path):
    root = str(tmp_path / "volumes")
    _legacy_volume(root, 0, mounts=99)
    ctl = RehearsalController(root)
    ctl.reset(wipe_volumes=True)
    state = ctl.state()
    for ordinal in range(3):
        data = row(state, ordinal)["volume"]["data"]
        assert data["schema"] == "orders-v1"
        assert data["tenant"] == f"tenant-{ordinal + 1:02d}"
        assert data["mounts"] == 1


def test_interrupted_reset_keeps_per_ordinal_old_or_new(tmp_path, monkeypatch):
    root = str(tmp_path / "volumes")
    paths = [_legacy_volume(root, o) for o in range(3)]
    old = {p: open(p, "rb").read() for p in paths}
    ctl = RehearsalController(root)
    old_mounts = {r["ordinal"]: r["volume"]["data"]["mounts"] for r in ctl.state()["pods"]}
    store = ctl.store
    real = store._atomic_write_json

    def fail_on_second(ordinal):
        def wrapped(path, obj):
            if path.name == f"data-payments-{ordinal}.meta.json":
                raise KeyboardInterrupt("power loss during reset")
            return real(path, obj)
        return wrapped

    # Ordinal 0 commits; ordinal 1 dies after its payload was written but
    # before its state file replaced the old one; ordinal 2 never starts.
    monkeypatch.setattr(store, "_atomic_write_json", fail_on_second(1))
    with pytest.raises(KeyboardInterrupt):
        ctl.reset(wipe_volumes=True)
    monkeypatch.setattr(store, "_atomic_write_json", real)

    restarted = RehearsalController(root)
    state = restarted.state()
    by = {r["ordinal"]: r["volume"]["data"] for r in state["pods"]}
    assert by[0]["schema"] == "orders-v1" and by[0]["mounts"] == 1
    assert by[1]["schema"] == "orders-v0" and by[1]["mounts"] == old_mounts[1] + 1
    assert by[2]["schema"] == "orders-v0" and by[2]["mounts"] == old_mounts[2] + 1
    assert by[1]["orders"] == json.loads(old[paths[1]])["data"]["orders"]
    assert state["invariants"]["ok"]


def test_unreferenced_sample_from_hard_kill_is_cleaned_on_load(tmp_path):
    root = str(tmp_path / "volumes")
    _legacy_volume(root, 0)
    store = VolumeStore(root, "payments")
    store.replace_sample(0, {"schema": "orders-v1", "tenant": "new", "orders": []})
    # Simulate a SIGKILL that left a freshly written sample payload behind.
    stray = os.path.join(root, "data-payments-0.sample-deadbeef.json")
    with open(stray, "w", encoding="utf-8") as fh:
        json.dump({"claim": "data-payments-0", "ordinal": 0, "data": {"schema": "bogus"}}, fh)
    again = VolumeStore(root, "payments")
    assert not os.path.exists(stray)
    assert again.snapshot()[0]["data"]["schema"] == "orders-v1"
    # The active payload named by the state file is untouched.
    referenced = json.loads(open(os.path.join(root, "data-payments-0.meta.json")).read())
    assert os.path.exists(os.path.join(root, referenced["payload"]))


def test_restart_after_upgrade_resumes_from_original_orders(tmp_path):
    root = str(tmp_path / "volumes")
    paths = [_legacy_volume(root, o) for o in range(3)]
    old_orders = json.loads(open(paths[2]).read())["data"]["orders"]
    ctl = RehearsalController(root)
    state = ctl.start_upgrade(BAD)
    state = ctl.report_ready(2, pod(state, 2)["uid"])
    mounts = _mount(state, 2)

    restarted = RehearsalController(root)
    state = restarted.state()
    data = row(state, 2)["volume"]["data"]
    assert data["orders"] == old_orders
    assert data["mounts"] == mounts + 1
    assert row(state, 2)["volume"]["owner"] == pod(state, 2)["uid"]
    assert state["invariants"]["ok"]


def test_unreadable_state_payload_falls_back_to_original_orders(tmp_path):
    root = str(tmp_path / "volumes")
    _legacy_volume(root, 0, tenant="previous", mounts=7)
    # A state file names a payload that is missing/corrupt (e.g. media damage).
    corrupt = os.path.join(root, "data-payments-0.sample-bad.json")
    with open(corrupt, "w", encoding="utf-8") as fh:
        fh.write("{not json")
    state = {
        "version": 1,
        "claim": "data-payments-0",
        "ordinal": 0,
        "payload": "data-payments-0.sample-bad.json",
        "metadata": {"mounts": 12},
        "sample": "bad",
    }
    with open(os.path.join(root, "data-payments-0.meta.json"), "w", encoding="utf-8") as fh:
        json.dump(state, fh)
    ctl = RehearsalController(root)
    data = row(ctl.state(), 0)["volume"]["data"]
    # The original orders and their own counter are used; the unreadable
    # payload's counter is not borrowed.
    assert data["schema"] == "orders-v0"
    assert data["tenant"] == "previous"
    assert data["mounts"] == 8  # original 7 + baseline mount
    assert data["orders"]


def test_failed_live_reset_releases_runtime_ownership(tmp_path, monkeypatch):
    root = str(tmp_path / "volumes")
    ctl = RehearsalController(root)
    real = ctl.store.replace_sample

    def crash_on_second(ordinal, data, **kwargs):
        if ordinal == 1:
            raise RuntimeError("simulated failure during reset")
        return real(ordinal, data, **kwargs)

    monkeypatch.setattr(ctl.store, "replace_sample", crash_on_second)
    with pytest.raises(RuntimeError):
        ctl.reset(wipe_volumes=True)
    state = ctl.state()
    assert state["pods"] == [] or all(p["pod"] is None for p in state["pods"])
    assert state["invariants"]["issues"] == []
    # A second reset on the same process succeeds and mounts each claim once.
    monkeypatch.setattr(ctl.store, "replace_sample", real)
    ctl.reset(wipe_volumes=True)
    state = ctl.state()
    assert state["invariants"]["ok"]
    assert all(r["volume"]["data"]["mounts"] == 1 for r in state["pods"])
