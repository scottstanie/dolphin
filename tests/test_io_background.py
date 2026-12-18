import os
import threading

import numpy as np
import pytest

from dolphin.io import BackgroundBlockWriter
from dolphin.io._background import BackgroundWriter
from dolphin.utils import gpu_is_available

GPU_AVAILABLE = gpu_is_available() and os.environ.get("NUMBA_DISABLE_JIT") != "1"


class FailingWriter(BackgroundWriter):
    """Writer that fails on one value and records the others."""

    def __init__(self, fail_on: int, **kwargs):
        self.fail_on = fail_on
        self.written: list[int] = []
        super().__init__(**kwargs)

    def write(self, value: int) -> None:
        if value == self.fail_on:
            msg = f"cannot write {value}"
            raise OSError(msg)
        self.written.append(value)


def test_background_writer_raises_write_error():
    writer = FailingWriter(fail_on=1, nq=0)
    for value in range(4):
        writer.queue_write(value)

    with pytest.raises(OSError, match="cannot write 1"):
        writer.notify_finished()
    assert writer.written == [0]
    # The error is reported one time only.
    writer.notify_finished()


def test_background_writer_failure_does_not_block_producer():
    writer = FailingWriter(fail_on=1, nq=1)

    def produce() -> None:
        for value in range(6):
            writer.queue_write(value)

    producer = threading.Thread(target=produce, daemon=True)
    producer.start()
    producer.join(timeout=10)
    assert not producer.is_alive()

    with pytest.raises(OSError, match="cannot write 1"):
        writer.notify_finished()


def test_background_block_writer_raises_write_error(tmp_path):
    writer = BackgroundBlockWriter()
    writer.queue_write(np.zeros((5, 10)), tmp_path / "missing.tif", 0, 0)

    with pytest.raises(ValueError, match="does not exist"):
        writer.notify_finished()
