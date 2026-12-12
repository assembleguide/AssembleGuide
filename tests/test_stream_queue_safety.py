import numpy as np

from server.stream import QueueSource, _END


def frame():
    return np.zeros((20, 30, 3), dtype=np.uint8)


def test_end_counts_discarded_frame():
    source = QueueSource((30, 20), maxsize=2)

    source.push(frame())
    source.push(frame())
    source.end()

    assert source.received == 2
    assert source.dropped == 1
    assert source.stats.top_unpaired == 1

    assert source.q.get_nowait()[2] == 1
    assert source.q.get_nowait() is _END


def test_end_is_idempotent():
    source = QueueSource((30, 20), maxsize=2)

    source.push(frame())
    source.end()
    source.end()

    assert source.dropped == 0
    assert source.q.get_nowait()[2] == 0
    assert source.q.get_nowait() is _END
    assert source.q.empty()


def test_push_after_end_is_ignored():
    source = QueueSource((30, 20), maxsize=1)

    source.end()
    source.push(frame())

    assert source.received == 0
    assert source.dropped == 0
    assert source.q.get_nowait() is _END


def test_queue_overflow_counts_drops():
    source = QueueSource((30, 20), maxsize=2)

    for _ in range(5):
        source.push(frame())

    assert source.received == 5
    assert source.dropped == 3
    assert source.stats.top_unpaired == 3

    assert source.q.get_nowait()[2] == 3
    assert source.q.get_nowait()[2] == 4


def test_pre_ready_discard_is_counted():
    source = QueueSource((30, 20), maxsize=2)

    source.push(frame())

    def ready():
        source.end()

    source.on_ready = ready

    assert list(source) == []
    assert source.dropped == 1
    assert source.stats.top_unpaired == 1
