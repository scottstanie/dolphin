from __future__ import annotations

import abc
import contextlib
import logging
from queue import Empty, Full, Queue
from threading import Event, Thread, current_thread, main_thread
from traceback import clear_frames
from typing import NamedTuple

logger = logging.getLogger("dolphin")

_DEFAULT_TIMEOUT = 0.5

__all__ = [
    "BackgroundReader",
    "BackgroundWorker",
    "BackgroundWriter",
]


class _ReadFailure(NamedTuple):
    error: BaseException


class BackgroundWorker(abc.ABC):
    """Base class for doing work in a background thread.

    After instantiating an object, a client sends it work with the `queue_work`
    method and retrieves the result with the `get_result` method (hopefully
    after doing something else useful in between).  The worker remains active
    until `notify_finished` is called.  Subclasses must define the `process`
    method.

    Parameters
    ----------
    num_work_queue : int
        Max number of work items to queue before blocking, <= 0 for unbounded.
    num_results_queue : int
        Max number of results to generate before blocking, <= 0 for unbounded.
    store_results : bool
        Whether to store return values of `process` method.  If True then
        `get_result` must be called once for every `queue_work` call.
    timeout : float
        Interval in seconds used to check for finished notification once work
        queue is empty.

    Notes
    -----
    The usual caveats about Python threading apply.  It's typically a poor
    choice for concurrency unless the global interpreter lock (GIL) has been
    released, which can happen in IO calls and compiled extensions.

    """

    def __init__(
        self,
        num_work_queue=0,
        num_results_queue=0,
        store_results=True,
        drop_unfinished_results=False,
        timeout=_DEFAULT_TIMEOUT,
        name="BackgroundWorker",
    ):
        self.name = name
        self.store_results = store_results
        self.timeout = timeout
        self._finished_event = Event()
        self._drop_unfinished_results = drop_unfinished_results
        self._work_queue = Queue(num_work_queue)
        if self.store_results:
            self._results_queue = Queue(num_results_queue)
        self._thread = Thread(target=self._consume_work_queue, name=name)
        self._thread.start()

    def _consume_work_queue(self):
        while main_thread().is_alive():
            if self._finished_event.is_set() and (
                self._drop_unfinished_results or self._work_queue.empty()
            ):
                return
            try:
                item = self._work_queue.get(timeout=self.timeout)
            except Empty:
                logger.debug(f"{self.name} timed out, checking if done")
                continue
            try:
                if item is None:
                    return
                args, kw = item
                result = self.process(*args, **kw)
            except BaseException as exc:
                if not self.store_results:
                    raise
                # GDAL datasets held by traceback locals can keep a corrupted
                # HDF5 source open across a retry in the same process.
                if exc.__traceback__ is not None:
                    clear_frames(exc.__traceback__)
                # Use the same queue so the caller receives every earlier
                # block before the exception at the failed block's position.
                result = _ReadFailure(exc)
            finally:
                self._work_queue.task_done()

            if self.store_results:
                logger.debug(f"{self.name} saving result in queue")
                while not (
                    self._drop_unfinished_results and self._finished_event.is_set()
                ):
                    try:
                        self._results_queue.put(result, timeout=self.timeout)
                        break
                    except Full:
                        logger.debug(f"{self.name} result queue full, waiting...")
                        continue
                if isinstance(result, _ReadFailure):
                    return

    @abc.abstractmethod
    def process(self, *args, **kw):
        """User-defined task to operate in background thread."""

    def queue_work(self, *args, **kw):
        """Add a job to the work queue to be executed.

        Blocks if work queue is full.
        Same input interface as `process`.
        """
        if self._finished_event.is_set():
            msg = "Attempted to queue_work after notify_finished!"
            raise RuntimeError(msg)
        self._work_queue.put((args, kw))

    def get_result(self):
        """Get the least-recent value from the result queue.

        Blocks until a result is available.
        Same output interface as `process`.
        """
        while True:
            try:
                result = self._results_queue.get(timeout=self.timeout)
                self._results_queue.task_done()
                break
            except Empty as e:
                logger.debug(f"{self.name} get_result timed out, checking if done")
                if self._finished_event.is_set():
                    msg = "Attempted to get_result after notify_finished!"
                    raise RuntimeError(msg) from e
                continue
        if isinstance(result, _ReadFailure):
            self._finished_event.set()
            raise result.error
        return result

    def notify_finished(self, timeout=None):
        """Signal that all work has finished.

        Indicate that no more work will be added to the queue, and block until
        all work has been processed.
        If `store_results=True` also block until all results have been retrieved.
        """
        if not self._finished_event.is_set():
            # Wake an idle get() without waiting for its polling timeout.
            # A full queue already wakes the worker, which checks the event
            # again after processing each item.
            with contextlib.suppress(Full):
                self._work_queue.put_nowait(None)
            self._finished_event.set()
        if self.store_results and not self._drop_unfinished_results:
            self._results_queue.join()
        self._thread.join(timeout)

    def __del__(self):
        if hasattr(self, "_thread") and self._thread is not current_thread():
            self.notify_finished()


class BackgroundWriter(BackgroundWorker):
    """Base class for writing data in a background thread.

    After instantiating an object, a client sends it data with the `queue_write`
    method.  The writer remains active until `notify_finished` is called.
    Subclasses must define the `write` method.

    Parameters
    ----------
    nq : int
        Number of write jobs that can be queued before blocking, <= 0 for
        unbounded.  Default is 1.
    timeout : float
        Interval in seconds used to check for finished notification once write
        queue is empty.

    """

    def __init__(self, nq=1, timeout=_DEFAULT_TIMEOUT, **kwargs):
        self._failure: Exception | None = None
        super().__init__(
            num_work_queue=nq,
            store_results=False,
            timeout=timeout,
            **kwargs,
        )

    # rename queue_work -> queue_write
    def queue_write(self, *args, **kw):
        """Add data to the queue to be written.

        Blocks if write queue is full.
        Same interfaces as `write`.
        """
        self.queue_work(*args, **kw)

    def process(self, *args, **kw) -> None:
        """Drain the queue after a failed write so bounded producers can finish."""
        if self._failure is None:
            try:
                self.write(*args, **kw)
            except Exception as exc:
                if exc.__traceback__ is not None:
                    clear_frames(exc.__traceback__)
                self._failure = exc

    def notify_finished(self, timeout: float | None = None) -> None:
        """Join the worker and propagate the first write error to the owner."""
        super().notify_finished(timeout)
        if not self._thread.is_alive() and self._failure is not None:
            error, self._failure = self._failure, None
            raise error

    @property
    def num_queued(self):
        """Number of items waiting in the queue to be written."""
        return self._work_queue.qsize()

    @abc.abstractmethod
    def write(self, *args, **kw):
        """User-defined method for writing data."""


class BackgroundReader(BackgroundWorker):
    """Base class for reading data in a background thread (pre-fetching).

    After instantiating an object, a client sends it data selection parameters
    (slices, indices, etc.) via the `queue_read` method and retrieves the result
    with the `get_data` method.  In order to get useful concurrency, that
    usually means you'll want to queue the read for the next data block before
    starting work on the current block.  The reader remains active until
    `notify_finished` is called and all blocks have been retrieved.  Subclasses
    must define the `read` method.

    Parameters
    ----------
    nq : int
        Number of read results that can be stored before blocking, <= 0 for
        unbounded.  Default is 1.
    timeout : float
        Interval in seconds used to check for finished notification once write
        queue is empty.

    """

    def __init__(self, nq=1, timeout=_DEFAULT_TIMEOUT, **kwargs):
        super().__init__(
            num_results_queue=nq,
            timeout=timeout,
            store_results=True,
            # If we're reading data, we don't care about the result queue
            drop_unfinished_results=True,
            **kwargs,
        )

    # rename queue_work -> queue_read
    def queue_read(self, *args, **kw):
        """Add selection parameters (slices, etc.) to the read queue to be processed.

        Same input interface as `read`.
        """
        self.queue_work(*args, **kw)

    # rename get_result -> get_data
    def get_data(self):
        """Retrieve the least-recently read chunk of data.

        Blocks until a result is available.
        Same output interface as `read`.
        """
        return self.get_result()

    # rename process -> read
    def process(self, *args, **kw):
        return self.read(*args, **kw)

    @abc.abstractmethod
    def read(self, *args, **kw):
        """User-defined method for reading a chunk of data."""
