"""Byte-bounded whole-shard read-ahead for sequential and batch consumers."""

import logging
from pathlib import Path
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from operator import index
from threading import Condition, Thread

from filelock import FileLock, Timeout

from ._webshart import _shuffled_shard_order

_PREFILL_MISS = object()


class GroupedShardOrder:
    """Shuffle complete groups after a fixed prefix, keeping the partial tail in place."""

    def __init__(self, count, group_size, prefix_groups, seed):
        full_groups, tail = divmod(count, group_size)
        if prefix_groups > full_groups + bool(tail):
            raise ValueError("prefix_groups exceeds the number of shard groups")
        self.count = count
        self.group_size = group_size
        self.prefix_groups = prefix_groups
        self.suffix = _shuffled_shard_order(max(0, full_groups - prefix_groups), seed)

    def __len__(self):
        return self.count

    def __getitem__(self, position):
        if not 0 <= position < self.count:
            raise IndexError("Shard order position is out of bounds")
        group, offset = divmod(position, self.group_size)
        index = group - self.prefix_groups
        if 0 <= index < len(self.suffix):
            return (self.prefix_groups + self.suffix[index]) * self.group_size + offset
        return position


def shard_order(count, shuffle_seed, group_size, prefix_groups):
    from .parquet import _integer

    group_size = _integer(group_size, "group_size", 1)
    prefix_groups = _integer(prefix_groups, "prefix_groups")
    if group_size != 1 or prefix_groups:
        if shuffle_seed is None:
            raise ValueError("group_size and prefix_groups require a shuffle seed")
        return GroupedShardOrder(count, group_size, prefix_groups, shuffle_seed)
    return range(count) if shuffle_seed is None else _shuffled_shard_order(count, shuffle_seed)


def tar_shard_prefill(count, directory, budget, parallelism, shard_size, acquire,
                      active_shards, shuffle_seed, group_size, prefix_groups, max_bytes, lookahead_windows):
    return SequentialShardPrefill(
        directory, budget, parallelism, shard_order(count, shuffle_seed, group_size, prefix_groups),
        shard_size, acquire, active_shards, max_bytes, lookahead_windows,
    )


class SequentialShardPrefill:
    def __init__(
        self, directory, budget, parallelism, order, shard_size, acquire, active_shards, max_bytes=None, lookahead_windows=1
    ):
        from .parquet import _integer

        self.directory = Path(directory)
        self.budget = budget
        self.max_bytes = None if max_bytes is None else _integer(max_bytes, "max_bytes")
        self.parallelism = parallelism
        self.active_shards = _integer(active_shards, "active_shards", 1)
        self.lookahead_windows = None if lookahead_windows is None else _integer(lookahead_windows, "lookahead_windows")
        self._order = order
        self.count = len(order)
        self.shard_size = shard_size
        self.acquire = acquire
        self.condition = Condition()
        self.first = None
        self.stopped = False
        self.error = None
        self.thread = None
        self.ready_range = None

    def acquire_with_reason(self, shard, reason):
        """Acquire a physical shard with the scheduler's reason for requesting it."""
        return self.acquire(shard, reason=reason)

    def shard_at(self, position):
        """Return the physical shard ID at a read-ahead position."""
        if not 0 <= position < self.count:
            raise IndexError("Shard order position is out of bounds")
        return self._order[position]

    def prefetch_positions(self, first):
        """Read-order positions eligible for prefetch before applying byte limits."""
        first = index(first)
        if not 0 <= first <= self.count:
            raise IndexError("Shard order position is out of bounds")
        stop = self.count
        if self.lookahead_windows is not None:
            stop = min(stop, first + self.active_shards * (1 + self.lookahead_windows))
        return range(first, stop)

    def advance(self, first):
        """Retire earlier shards and refill from this position in the order."""
        first = self.prefetch_positions(first).start
        with self.condition:
            if self.error is not None:
                raise self.error
            if self.first is not None and first < self.first:
                raise ValueError("Start a new prefill cursor when rewinding.")
            self.first = first
            if self.thread is None and not self.stopped:
                self.thread = Thread(
                    target=self._run, name="webshart-prefill", daemon=True
                )
                self.thread.start()
            self.condition.notify_all()

    def close(self):
        with self.condition:
            self.stopped = True
            self.condition.notify_all()
        if self.thread is not None:
            self.thread.join()

    def _run(self):
        lock = FileLock(self.directory / ".webshart-prefill.lock")
        try:
            while True:
                try:
                    lock.acquire(timeout=0)
                    break
                except Timeout:
                    with self.condition:
                        if self.condition.wait_for(lambda: self.stopped, timeout=1):
                            return
            with ThreadPoolExecutor(max_workers=self.parallelism) as pool:
                self._fill(pool)
        except Exception as exc:
            with self.condition:
                logging.getLogger(__name__).exception("Sequential shard prefill failed")
                self.error = exc.with_traceback(None)
        finally:
            lock.release()

    def _acquire(self, shard):
        try:
            return self.acquire(shard)
        except OSError as exc:
            logging.getLogger(__name__).warning(
                "Could not prefill shard %d. The reader will fetch it on demand: %s", shard, exc
            )
            return _PREFILL_MISS

    def _fill(self, pool):
        resident = deque()
        running = set()
        used = 0
        next_shard = self.first
        checked_first = None
        fits = False
        reported_full = False
        while True:
            with self.condition:
                if self.stopped:
                    return
                first = self.first
                while resident and resident[0][0] < first and resident[0][2].done():
                    used -= resident.popleft()[1]
                if first != checked_first:
                    positions = self.prefetch_positions(first)
                    active_bytes = sum(
                        self.shard_size(self._order[position])
                        for position in positions[:self.active_shards]
                    )
                    fits = active_bytes <= self.budget
                    limit = self.budget if self.max_bytes is None else min(self.budget, max(active_bytes, self.max_bytes))
                    checked_first = first
                if not fits and not running:
                    resident.clear()
                    used = 0
                    next_shard = first
                next_shard = max(next_shard, first)
                while (
                    fits and next_shard < positions.stop and len(running) < self.parallelism
                ):
                    shard = self._order[next_shard]
                    size = self.shard_size(shard)
                    if used + size > limit:
                        break
                    # The future owns the read lease until the consumer moves past it.
                    future = pool.submit(self._acquire, shard)
                    running.add(future)
                    resident.append((next_shard, size, future))
                    used += size
                    next_shard += 1
                    del future
                if not running:
                    stop = next((pos for pos, _, task in resident if task.result() is _PREFILL_MISS), next_shard)
                    self.ready_range = (first, stop)
                    if not reported_full and first < stop == next_shard:
                        logging.getLogger(__name__).info(
                            "Sequential shard prefill holds %d shards (%d of %d bytes).",
                            len(resident),
                            used,
                            limit,
                        )
                        reported_full = True
                    self.condition.wait_for(lambda: self.stopped or self.first != first)
                    continue
            done, running = wait(running, return_when=FIRST_COMPLETED)
            while done:
                done.pop().result()


class BatchShardPrefill:
    """Read ahead by physical shard ID and keep leases for the latest batch plan."""

    def __init__(self, count, budget, parallelism, shard_size, acquire, max_bytes=None):
        from .parquet import _integer

        self.count = count
        self.budget = budget if max_bytes is None else min(budget, _integer(max_bytes, "max_bytes"))
        self.parallelism = parallelism
        self.shard_size = shard_size
        self.acquire = acquire
        self._pool = ThreadPoolExecutor(max_workers=parallelism, thread_name_prefix="webshart-batch")
        self._condition = Condition()
        self._wanted = {}
        self._running = {}
        self._leases = {}
        self._errors = {}
        self._closed = False

    def update(self, shards):
        """Replace the plan with unique physical shard IDs in next-use order.

        Only shards that fit the byte budget are prefetched. Readers can access
        all other shards normally. Overlapping plans retain their shared leases.
        """
        with self._condition:
            if self._closed:
                raise RuntimeError("Batch prefill cursor is closed")
            previous = self._wanted
        sizes = {}
        remaining = self.budget
        for shard in dict.fromkeys(shards):
            shard = index(shard)
            if not 0 <= shard < self.count:
                raise IndexError("Physical shard index is out of bounds")
            if remaining:
                size = previous.get(shard)
                if size is None:
                    size = self.shard_size(shard)
                if size <= remaining:
                    sizes[shard] = size
                    remaining -= size
        with self._condition:
            if self._closed:
                raise RuntimeError("Batch prefill cursor is closed")
            self._wanted = sizes
            for retained in (self._leases, self._errors):
                for shard in retained.keys() - sizes.keys():
                    del retained[shard]
            self._schedule()
            self._condition.notify_all()

    def _schedule(self):
        # A retired in-flight download keeps its reservation until it finishes.
        reserved = sum(self._running.values()) + sum(self._wanted[i] for i in self._leases)
        for shard, size in self._wanted.items():
            if shard in self._running or shard in self._leases or shard in self._errors:
                continue
            if len(self._running) >= self.parallelism or reserved + size > self.budget:
                break
            self._running[shard] = size
            reserved += size
            self._pool.submit(self._download, shard)

    def _download(self, shard):
        error = None
        try:
            lease = self.acquire(shard)
        except BaseException as exc:
            lease = None
            error = exc.with_traceback(None)
        with self._condition:
            del self._running[shard]
            if shard in self._wanted:
                if error is None:
                    self._leases[shard] = lease
                else:
                    self._errors[shard] = error
            del lease
            self._schedule()
            self._condition.notify_all()

    def wait(self, shards):
        """Wait for the planned subset of these shards, surfacing download errors."""
        ids = set(shards)
        with self._condition:
            while True:
                if self._closed:
                    raise RuntimeError("Batch prefill cursor is closed")
                missing = (ids & self._wanted.keys()) - self._leases.keys()
                for shard in missing & self._errors.keys():
                    raise self._errors[shard]
                if not missing:
                    return
                self._condition.wait()

    def close(self):
        with self._condition:
            self._closed = True
            self._wanted = {}
            self._leases.clear()
            self._errors.clear()
            self._condition.notify_all()
        self._pool.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
