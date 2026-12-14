"""One pipe owner. Socket handlers never read each other's tokens or block a GPU step."""
from contextlib import contextmanager
from queue import Queue, Empty, Full
import json
import select
import subprocess
import threading
import time

from protocol import compact


class Busy(Exception):
    pass


class BatchWorker:
    capacity = 4
    backlog = 16

    def __init__(self, binary, *flags):
        self.command = [binary, "--http-worker", *flags]
        self.condition = threading.Condition()
        self.jobs = {}  # insertion order is admission order
        self.active = set()
        self.sequence = 0
        self.thread = self.process = None
        self.closed = False
        self.counts = dict(decoding=0, preparing=0, prefilling=0)
        self.cancelled = self.completed = 0

    def _open(self):
        proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            if not select.select([proc.stdout], [], [], 120)[0] or proc.stdout.readline() != b"ready\n":
                raise RuntimeError("Batch worker failed to start")
            return proc
        except BaseException:
            self._stop(proc)
            raise

    @staticmethod
    def _stop(proc):
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdin.close()
        proc.stdout.close()

    def start(self):
        self.process = self._open()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        if self.process and self.process.poll() is None:
            self.process.terminate()
        if self.thread:
            self.thread.join(timeout=5)

    def status(self):
        with self.condition:
            return dict(mode="continuous", capacity=self.capacity, queue_limit=self.backlog,
                        queued=len(self.jobs.keys() - self.active), completed=self.completed,
                        cancelled=self.cancelled, **self.counts)

    @contextmanager
    def turn(self, request, client=None):
        replies = Queue(maxsize=256)
        with self.condition:
            if self.closed:
                raise RuntimeError("Shutting down")
            if len(self.jobs) >= self.capacity + self.backlog:
                raise Busy()
            self.sequence += 1
            ident = self.sequence
            job = dict(id=ident, **(request if "media" in request else {"turn": request}))
            self.jobs[ident] = (job, replies)
            self.condition.notify()

        def read():
            while True:
                if client is not None and select.select([client], [], [], 0)[0]:
                    raise ConnectionAbortedError()
                try:
                    line = replies.get(timeout=.025)
                except Empty:
                    continue
                if line is None:
                    raise RuntimeError("Worker stopped or client fell behind")
                yield line
                if line.startswith(("done ", "error ")):
                    return

        try:
            yield read()
        finally:
            with self.condition:
                if self.jobs.pop(ident, None) is not None:
                    self.cancelled += 1
                    self.condition.notify()

    def _tick(self):
        # A client that vanished during the last step is cancelled before
        # its seat is reused. Active and queued requests never share a KV row.
        cancel = list(self.active - self.jobs.keys())
        self.active.difference_update(cancel)
        submit = []
        for ident, (job, _) in self.jobs.items():
            if len(self.active) == self.capacity:
                break
            if ident not in self.active:
                self.active.add(ident)
                submit.append(job)
        return dict(cancel=cancel, submit=submit)

    @staticmethod
    def _fail(replies):
        while True:
            try:
                replies.put_nowait(None)
                return
            except Full:
                try:
                    replies.get_nowait()
                except Empty:
                    pass

    def _deliver(self, result):
        self.counts = {k: result[k] for k in self.counts}
        for key, lines in result["lines"].items():
            ident = int(key)
            if ident not in self.jobs:
                continue
            replies = self.jobs[ident][1]
            try:
                for line in lines:
                    replies.put_nowait(line)
            except Full:
                self._fail(replies)
                self.jobs.pop(ident)
                self.cancelled += 1
                continue
            if lines[-1].startswith(("done ", "error ")):
                self.jobs.pop(ident)
                self.active.remove(ident)
                self.completed += 1

    def _abort(self):
        with self.condition:
            for _, replies in self.jobs.values():
                self._fail(replies)
            self.jobs.clear()
            self.active.clear()
            self.counts = dict.fromkeys(self.counts, 0)
        self._stop(self.process)
        self.process = None

    def _run(self):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.closed or self.jobs or self.active)
                    if self.closed:
                        return
                    command = self._tick()
                try:
                    if self.process is None:
                        self.process = self._open()
                    p = self.process
                    p.stdin.write((compact(command) + "\n").encode())
                    p.stdin.flush()
                    if not select.select([p.stdout], [], [], 120)[0]:
                        raise TimeoutError()
                    result = json.loads(p.stdout.readline())
                    with self.condition:
                        self._deliver(result)
                    if result["preparing"] and not (result["decoding"] or result["prefilling"]):
                        time.sleep(.003)
                except (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError):
                    # The worker may have mutated KV. Never replay a partial reply.
                    self._abort()
        finally:
            self._abort()
