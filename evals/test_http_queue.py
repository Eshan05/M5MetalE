"""Offline scheduler checks. Synthetic events, no model, sockets or credentials."""
from contextlib import ExitStack
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
from batching import BatchWorker, Busy


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.worker = BatchWorker("unused")
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)

    def enter(self):
        return self.stack.enter_context(self.worker.turn(dict(pieces=["test"], limit=2)))

    def deliver(self, lines):
        self.worker._deliver(dict(lines=lines, decoding=0, preparing=0, prefilling=0))

    def test_bounded_fifo_cancel_queued_and_active(self):
        rows = [self.enter() for _ in range(20)]
        with self.assertRaises(Busy):
            self.enter()
        tick = self.worker._tick()
        self.assertEqual([row["id"] for row in tick["submit"]], [1,2,3,4])
        self.assertEqual(self.worker.status()["queued"], 16)
        # The fifth row and an active row disappear while the GPU is busy.
        self.worker.jobs.pop(5)
        self.worker.jobs.pop(2)
        self.deliver({"2":["bytes QQ=="]})
        tick = self.worker._tick()
        self.assertEqual(tick["cancel"], [2])
        self.assertEqual([row["id"] for row in tick["submit"]], [6])
        self.deliver({"6":["start 1 0","bytes Qg==","done stop 2"], "1":["error context"]})
        self.assertEqual(list(rows[5]), ["start 1 0","bytes Qg==","done stop 2"])
        self.assertEqual(list(rows[0]), ["error context"])

    def test_backpressure_is_per_client(self):
        slow, fast = self.enter(), self.enter()
        self.worker._tick()
        self.deliver({"1":["start 1 0"] + ["bytes QQ=="]*256, "2":["start 2 0", "done stop 1"]})
        self.assertEqual(list(fast), ["start 2 0", "done stop 1"])
        self.assertEqual(self.worker._tick()["cancel"], [1])
        with self.assertRaises(RuntimeError):
            list(slow)

    def test_abort_settles_pending_and_does_not_reuse_ids(self):
        rows = [self.enter() for _ in range(6)]
        self.worker._tick()
        self.worker._abort()
        for reply in rows:
            with self.assertRaises(RuntimeError):
                next(reply)
        self.enter()
        self.assertEqual(self.worker._tick()["submit"][0]["id"], 7)
