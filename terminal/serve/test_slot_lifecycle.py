"""CPU-only tests for per-slot readiness, leases, and compatible state restore."""
import threading
import unittest

from serve.server_parts.slot_lifecycle import (
    IncompatibleState,
    LeaseConflict,
    SlotConfig,
    SlotLifecycle,
    SlotLifecycleError,
)


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class SlotLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.lifecycle = SlotLifecycle(clock=self.clock)
        self.config = SlotConfig("model-a", 4096, "f16")
        self.lifecycle.add("slot-0", self.config, stage="ready", value={"turn": 1})
        self.lifecycle.add("slot-1", SlotConfig("model-b", 8192, "q8_0"), stage="unloaded")

    def test_all_readiness_stages_are_exposed_per_slot(self):
        for stage in ("unloaded", "loading", "ready", "busy", "draining", "error"):
            with self.subTest(stage=stage):
                lifecycle = SlotLifecycle(clock=self.clock)
                lifecycle.add("slot", self.config, stage=stage)
                if stage == "error":
                    lifecycle.transition("slot", "loading")
                    lifecycle.transition("slot", "error", detail="failed load")
                view = lifecycle.view("slot")
                self.assertEqual(view["stage"], stage)
                self.assertEqual(view["detail"], "failed load" if stage == "error" else "")

    def test_lease_conflict_release_and_expiration_use_injected_clock(self):
        lease = self.lifecycle.acquire("slot-0", "pool-a", 5)
        self.assertEqual(self.lifecycle.view("slot-0")["stage"], "draining")
        with self.assertRaises(LeaseConflict):
            self.lifecycle.acquire("slot-0", "pool-b", 5)
        self.assertFalse(self.lifecycle.release("slot-0", lease.id, "pool-b"))
        self.assertTrue(self.lifecycle.release("slot-0", lease.id, "pool-a"))
        self.assertEqual(self.lifecycle.view("slot-0")["stage"], "ready")

        expiring = self.lifecycle.acquire("slot-0", "pool-a", 2)
        self.clock.advance(2)
        self.assertIsNone(self.lifecycle.view("slot-0")["lease"])
        replacement = self.lifecycle.acquire("slot-0", "pool-b", 2)
        self.assertNotEqual(expiring.id, replacement.id)

    def test_busy_stage_stays_busy_while_lease_is_active(self):
        self.lifecycle.transition("slot-0", "busy")
        lease = self.lifecycle.acquire("slot-0", "pool-a", 5)
        view = self.lifecycle.view("slot-0")
        self.assertEqual(view["stage"], "busy")
        self.assertEqual(view["lease"], lease)

    def test_release_of_expired_lease_returns_false(self):
        lease = self.lifecycle.acquire("slot-0", "pool-a", 1)
        self.clock.advance(1)
        self.assertFalse(self.lifecycle.release("slot-0", lease.id, "pool-a"))

    def test_acquire_rejects_non_finite_non_positive_and_invalid_inputs(self):
        for ttl in (0, -1, float("nan"), float("inf"), float("-inf")):
            with self.subTest(ttl=ttl):
                with self.assertRaises(SlotLifecycleError):
                    self.lifecycle.acquire("slot-0", "pool-a", ttl)
        with self.assertRaises(SlotLifecycleError):
            self.lifecycle.acquire("slot-0", "", 1)
        with self.assertRaises(SlotLifecycleError):
            self.lifecycle.acquire("missing", "pool-a", 1)

    def test_acquire_rejects_slots_that_are_not_ready_or_busy(self):
        for stage in ("unloaded", "loading", "draining", "error"):
            with self.subTest(stage=stage):
                lifecycle = SlotLifecycle(clock=self.clock)
                lifecycle.add("slot", self.config, stage=stage)
                with self.assertRaises(SlotLifecycleError):
                    lifecycle.acquire("slot", "pool-a", 1)

    def test_view_clears_detail_when_lease_masks_stage_as_draining(self):
        self.lifecycle.acquire("slot-0", "pool-a", 5)
        self.lifecycle.transition("slot-0", "error", detail="old failure")
        view = self.lifecycle.view("slot-0")
        self.assertEqual(view["stage"], "draining")
        self.assertEqual(view["detail"], "")

    def test_transition_rejects_invalid_edges_and_unknown_stages(self):
        with self.assertRaises(SlotLifecycleError):
            self.lifecycle.transition("slot-1", "busy")
        with self.assertRaises(SlotLifecycleError):
            self.lifecycle.transition("slot-0", "unknown")
        self.lifecycle.transition("slot-0", "loading")
        self.lifecycle.transition("slot-0", "error", detail="load failed")
        self.assertEqual(self.lifecycle.view("slot-0")["detail"], "load failed")

    def test_add_rejects_unknown_duplicate_and_empty_slot_ids(self):
        with self.assertRaises(SlotLifecycleError):
            self.lifecycle.add("", self.config)
        with self.assertRaises(SlotLifecycleError):
            self.lifecycle.add("slot-0", self.config)
        with self.assertRaises(SlotLifecycleError):
            self.lifecycle.add("slot-x", self.config, stage="unknown")
        with self.assertRaises(SlotLifecycleError):
            self.lifecycle.view("missing")

    def test_restore_rejects_live_lease_without_changing_slot(self):
        lease = self.lifecycle.acquire("slot-0", "pool-a", 5)
        with self.assertRaises(LeaseConflict):
            self.lifecycle.restore("slot-0", self.config, {"turn": 2}, lambda *_: {"turn": 2})
        view = self.lifecycle.view("slot-0")
        self.assertEqual(view["value"], {"turn": 1})
        self.assertEqual(view["lease"], lease)
        self.assertEqual(view["stage"], "draining")

    def test_concurrent_restore_is_serialized_and_failure_rolls_back(self):
        entered_first = threading.Event()
        release_first = threading.Event()
        second_started = threading.Event()
        entered_second = threading.Event()
        callback_order = []
        errors = []

        def first_apply(_slot_id, _config, _value):
            callback_order.append("first-enter")
            entered_first.set()
            self.assertTrue(release_first.wait(2))
            callback_order.append("first-exit")
            return {"turn": 2}

        def second_apply(*_):
            entered_second.set()
            callback_order.append("second-enter")
            raise RuntimeError("second restore failed")

        def first_restore():
            try:
                self.lifecycle.restore("slot-0", self.config, {"turn": 2}, first_apply)
            except BaseException as exc:
                errors.append(exc)

        def second_restore():
            second_started.set()
            try:
                self.lifecycle.restore("slot-0", self.config, {"turn": 3}, second_apply)
            except BaseException as exc:
                errors.append(exc)

        first = threading.Thread(target=first_restore)
        second = threading.Thread(target=second_restore)
        first.start()
        self.assertTrue(entered_first.wait(2))
        second.start()
        self.assertTrue(second_started.wait(2))
        self.assertFalse(entered_second.wait(0.1))
        release_first.set()
        first.join(2)
        second.join(2)

        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(callback_order, ["first-enter", "first-exit", "second-enter"])
        self.assertEqual(len(errors), 1)
        self.assertRegex(str(errors[0]), "second restore failed")
        view = self.lifecycle.view("slot-0")
        self.assertEqual((view["stage"], view["value"]), ("ready", {"turn": 2}))

    def test_transition_is_rejected_while_restore_callback_is_running(self):
        entered = threading.Event()
        release = threading.Event()
        errors = []

        def apply(*_):
            entered.set()
            self.assertTrue(release.wait(2))
            return {"turn": 2}

        def restore():
            try:
                self.lifecycle.restore("slot-0", self.config, {"turn": 2}, apply)
            except BaseException as exc:
                errors.append(exc)

        worker = threading.Thread(target=restore)
        worker.start()
        self.assertTrue(entered.wait(2))
        with self.assertRaises(SlotLifecycleError):
            self.lifecycle.transition("slot-0", "error", detail="racing transition")
        release.set()
        worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(self.lifecycle.view("slot-0")["stage"], "ready")

    def test_restore_is_directed_and_publishes_only_to_requested_slot(self):
        calls = []

        def apply(slot_id, config, value):
            calls.append((slot_id, config))
            return dict(value)

        restored = self.lifecycle.restore("slot-0", self.config, {"turn": 2}, apply)
        self.assertEqual(restored, {"turn": 2})
        self.assertEqual(calls, [("slot-0", self.config)])
        self.assertEqual(self.lifecycle.view("slot-0")["value"], {"turn": 2})
        self.assertIsNone(self.lifecycle.view("slot-1")["value"])

    def test_restore_rejects_model_context_or_kv_dtype_mismatch(self):
        for config in (
            SlotConfig("other-model", 4096, "f16"),
            SlotConfig("model-a", 2048, "f16"),
            SlotConfig("model-a", 4096, "q8_0"),
        ):
            with self.subTest(config=config):
                with self.assertRaises(IncompatibleState):
                    self.lifecycle.restore("slot-0", config, {"turn": 2}, lambda *_: None)
                self.assertEqual(self.lifecycle.view("slot-0")["value"], {"turn": 1})

    def test_restore_failure_rolls_back_stage_detail_and_value(self):
        self.lifecycle.transition("slot-0", "error", detail="prior failure")

        def fail(*_):
            raise RuntimeError("restore failed")

        with self.assertRaisesRegex(RuntimeError, "restore failed"):
            self.lifecycle.restore("slot-0", self.config, {"turn": 2}, fail)
        view = self.lifecycle.view("slot-0")
        self.assertEqual((view["stage"], view["detail"], view["value"]),
                         ("error", "prior failure", {"turn": 1}))


if __name__ == "__main__":
    unittest.main()
