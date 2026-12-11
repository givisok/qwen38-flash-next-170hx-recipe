#!/usr/bin/env python3
"""fix49-patch.py <tree> - offer 49 (2026-12-11): the fork-side change of the
trial branch jump/fix49-pp-recv-post-at-once, applied to a clean tree of the
candidate a7969e711d + jump/trial-a796-69899 (9ce787768d).

vllm/v1/worker/gpu/pp_utils.py: PPHandler.receive posts the sampled-token
receive at once on every transport. Between the production base (f8d35134)
and the candidate (a7969e711d) upstream began to defer an NCCL receive to the
end of step T+pp_size-1. On the qwen38 rig (three PP stages over PCIe without
P2P, the fork's PLE row reader syncing the first stage's stream at the start
of a step) that made the first stage wait for the second stage's post of the
same ring slot at every step, and the pipeline ran two stages wide.

tests/v1/worker/test_pp_utils.py: the two tests that asserted the deferral
now assert the posting at once; the other tests of the file hold as they are.

Every replacement must find its text exactly once: otherwise nothing is
written. The tree's git state is not touched (commit by hand).
"""
import pathlib
import sys


def swap(path, old, new):
    s = path.read_text()
    if s.count(old) != 1:
        raise SystemExit(f"{path.name}: the text to replace is found {s.count(old)} times, not once:\n{old[:90]}")
    path.write_text(s.replace(old, new))


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    w = pathlib.Path(sys.argv[1])
    src = w / "vllm/v1/worker/gpu/pp_utils.py"
    swap(
        src,
        """    With NCCL broadcasts, non-last ranks post step T's receive at the end of
    step T+pp_size-1, not after step T's forward, where it would hold a CU
    until the last rank samples step T. It must precede the next step's
    activation receive: the broadcast is relayed between non-last ranks, so
    where streams share a hardware queue (ROCm) the two can deadlock.
    Copy-engine receives are posted at once: their wait holds no SMs, and the
    last rank's next send waits for them.
""",
        """    Step T's receive is posted in step T on every transport. (Upstream defers
    an NCCL receive to the end of step T+pp_size-1, so it holds no CU until
    the last rank samples step T. On the qwen38 rig - three stages over PCIe
    without P2P, NCCL 2.30.7, and a first stage that syncs its stream at the
    start of a step - the deferral put step T's receive event into that
    stream one hop before the stage consumed it: the stage then waited for
    the second stage to post the same slot at every step, and the pipeline
    ran two stages wide. Measured 2026-12-11 before this change: 66 ms a
    mixed step, a cold prompt beside six decoders 29.6 s against 15.5 on
    the previous base, 5-9 ms a decode step at 4-6 streams. Copy-engine
    receives were posted at once already.)
""",
    )
    swap(
        src,
        """        # The first receive initializes pp_broadcast; deferring it can block an
        # activation send on a peer that has not joined yet.
        immediate = not self._broadcast_ready or not isinstance(
            self.broadcasts["sampled"], NcclBroadcast
        )
        self._broadcast_ready = True
        self._post_recvs(len(self.queue) if immediate else 1)
""",
        """        # Posted at once: deferring an NCCL receive to the end of step
        # T+pp_size-1 made a first stage that syncs its stream at the start of
        # a step wait for the second stage's post (the class docstring).
        self._post_recvs(len(self.queue))
        self._broadcast_ready = True
""",
    )
    test = w / "tests/v1/worker/test_pp_utils.py"
    swap(
        test,
        '''def test_first_receive_initializes_broadcast_immediately():
    """Only the first receive is posted before its outputs are consumed."""
    posted: list[int] = []
    handler = _handler(posted)
    handler._broadcast_ready = False

    _step(handler, _decode_batch(3))
    assert posted == [3]
    assert isinstance(handler.queue[-1], pp_utils.PendingRecv)

    _step(handler, _decode_batch(4))
    assert posted == [3]
    assert isinstance(handler.queue[-1], pp_utils.DeferredRecv)
''',
        '''def test_every_receive_is_posted_at_once():
    """Every receive is posted in its own step, before its outputs are consumed
    (the qwen38 rig, 2026-12-11: a deferred NCCL receive made the first stage
    wait for the second stage's post at every step)."""
    posted: list[int] = []
    handler = _handler(posted)
    handler._broadcast_ready = False

    _step(handler, _decode_batch(3))
    assert posted == [3]
    assert isinstance(handler.queue[-1], pp_utils.PendingRecv)

    _step(handler, _decode_batch(4))
    assert posted == [3, 4]
    assert isinstance(handler.queue[-1], pp_utils.PendingRecv)
''',
    )
    swap(
        test,
        '''@pytest.mark.parametrize("pp_size", [2, 4])
def test_receive_is_posted_at_end_of_step_before_consume(pp_size):
    """Step T's receive is posted at the end of step T+pp_size-1, before step
    T+pp_size receives its activations."""
    posted: list[int] = []
    handler = _handler(posted, pp_size=pp_size)

    _step(handler, _decode_batch(3))
    assert isinstance(handler.queue[-1], pp_utils.DeferredRecv)
    for num_reqs in range(4, 4 + pp_size - 2):
        _step(handler, _decode_batch(num_reqs))
        assert posted == []

    _step(handler, _decode_batch(9))
    assert posted == [3]

    outputs = pp_utils.PPHandler.get_prev_sampled_outputs(handler)
    assert posted == [3]
    assert outputs is not None
    handler.main_stream.wait_event.assert_called_once()
''',
        '''@pytest.mark.parametrize("pp_size", [2, 4])
def test_receive_is_posted_at_once_and_consumed_pp_size_steps_later(pp_size):
    """Step T's receive is posted in step T and consumed pp_size steps later:
    by then the last rank has sampled step T."""
    posted: list[int] = []
    handler = _handler(posted, pp_size=pp_size)

    _step(handler, _decode_batch(3))
    assert posted == [3]
    assert isinstance(handler.queue[-1], pp_utils.PendingRecv)

    for num_reqs in range(4, 4 + pp_size - 1):
        _step(handler, _decode_batch(num_reqs))
    assert posted == [3, *range(4, 4 + pp_size - 1)]

    outputs = pp_utils.PPHandler.get_prev_sampled_outputs(handler)
    assert posted == [3, *range(4, 4 + pp_size - 1)]
    assert outputs is not None
    handler.main_stream.wait_event.assert_called_once()
''',
    )
    print(f"patched {src} and {test}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
