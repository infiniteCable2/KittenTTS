"""Streaming invariants, independent of weights and CUDA."""
import importlib.util
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


spec = importlib.util.spec_from_file_location(
    "pcm_stream", Path(__file__).parents[1] / "kittenml/kittentts2/pcm_stream.py")
stream = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stream)


class Source(np.ndarray):
    def clone(self):
        return self.copy()


@pytest.mark.parametrize("length", [0, 1, 21, 22, 23, 38, 101, 4096])
def test_each_sample_once_and_bounded_decoder_work(length):
    hop = 8
    windows, frames = [], []

    def decode(ids, cached, final, origin):
        assert ids[0] == origin
        windows.append(len(ids))
        if cached is not None:
            assert cached.size and cached[0] == ids[0] * hop
        wave = np.arange(ids[0] * hop, (ids[-1] + 1 + (3 if final else 0)) * hop,
                         dtype=np.float32)
        return wave, wave.view(Source)

    decoder = stream.WindowedPcm(16, hop, decode, frames.append)
    for token in range(length):
        decoder.push(token)
        if token == 21:
            assert sum(map(len, frames)) == 16 * hop - hop // 8
    decoder.finish()
    if length:
        np.testing.assert_allclose(np.concatenate(frames), np.arange((length + 3) * hop),
                                   rtol=2e-7)
        assert max(windows) <= 16 + decoder.left + decoder.right
        assert sum(windows) <= length * 2
    else:
        assert not frames and not windows


def test_token_sink_excludes_reference_and_controls():
    received = []
    sink = stream.CodecTokenSink(SimpleNamespace(audio_id_base=200, audio_id_end=203),
                                 SimpleNamespace(push=received.append), lambda: None)
    sink.put(np.array([[200, 202, 17]]))
    for value in (199, 201, 202, 203, 17):
        sink.put(np.array([value]))
    sink.end()
    assert received == [1, 2]


def test_playout_budget_can_grow_and_shrink_within_one_generation():
    now = [0.0]
    lead = [3.0]
    def decode(ids, cached, final, origin):
        wave = np.arange(origin * 8, (origin + len(ids) + (3 if final else 0)) * 8, dtype=np.float32)
        return wave, wave.view(Source)
    output = []
    decoder = stream.WindowedPcm(16, 8, decode, output.append, playout_seconds=lambda: lead[0],
                                 clock=lambda: now[0])
    for token in range(90):
        now[0] += 0.02
        decoder.push(token)
        if token == 53:
            lead[0] = 0
    decoder.finish()
    # The first block withholds a tail, subsequent blocks return the previous tail.
    assert [len(frame) for frame in output[:3]] == [16 * 8 - 1, 32 * 8, 16 * 8]
    np.testing.assert_allclose(np.concatenate(output), np.arange(93*8), rtol=2e-7)


@pytest.mark.parametrize("rate", [0.75, 0.9, 0.96, 1.15, 1.3, 1.5])
def test_tempo_keeps_one_sample_clock_across_windows(rate):
    hop = 32
    frames = []

    def sample(token):
        return round(2 * token / rate) * (hop // 2)

    def decode(ids, cached, final, origin):
        start = sample(origin)
        if cached is not None:
            assert cached[0] == start
        end = sample(origin + len(ids) + (3 if final else 0))
        wave = np.arange(start, end, dtype=np.float32)
        return wave, wave.view(Source)

    decoder = stream.WindowedPcm(17, hop, decode, frames.append, rate)
    for token in range(250):
        decoder.push(token)
    decoder.finish()
    np.testing.assert_allclose(np.concatenate(frames), np.arange(sample(253)), rtol=2e-7)


@pytest.mark.parametrize("bad_rate", [True, float("nan"), 0, 0.74, 1.51, "fast"])
def test_invalid_tempo_is_rejected(bad_rate):
    with pytest.raises(ValueError, match="speaking_rate"):
        stream.validate_speaking_rate(bad_rate)


def test_delivers_before_producer_completion_and_closes_with_backpressure():
    cleaned = threading.Event()
    entered_third_send = threading.Event()

    def produce(send, checkpoint):
        try:
            send(1)
            send(2)
            entered_third_send.set()
            while True:
                checkpoint()
                send(3)
        finally:
            cleaned.set()

    reader = stream.pcm_from_producer(produce)
    assert next(reader) == 1
    assert entered_third_send.wait(2)
    assert not cleaned.is_set()
    reader.close()
    assert cleaned.is_set()


def test_preserves_producer_exception_after_first_frame():
    def produce(send, _checkpoint):
        send(1)
        raise ValueError("decoder failed")

    reader = stream.pcm_from_producer(produce)
    assert next(reader) == 1
    with pytest.raises(ValueError, match="decoder failed"):
        next(reader)



@pytest.mark.parametrize("rate", [0.75, 0.96, 1.0, 1.5])
def test_preview_is_context_only_and_the_join_precedes_the_token_boundary(rate):
    output, events = [], []
    hop = 960
    width = 120
    boundary = 0

    def sample(index):
        return round(2 * index / rate) * (hop // 2)

    def decode(ids, cached, final, origin):
        nonlocal boundary
        start = sample(origin)
        if cached is not None:
            np.testing.assert_array_equal(cached, np.arange(start, boundary))
        end = sample(origin + len(ids) + (3 if final else 0))
        boundary = end if final else sample(origin + len(ids) - 6)
        wave = np.full(end - start, len(output) + 1, dtype=np.float32)
        excitation = np.arange(start, end).view(Source)
        # Preview must never leak, even when it contains unusable values.
        wave[boundary - start:] = np.nan
        excitation[boundary - start:] = -1
        return wave, excitation

    decoder = stream.WindowedPcm(16, hop, decode, output.append, rate,
                                 window_observer=lambda **row: events.append(row))
    for token in range(38):
        decoder.push(token)
    assert sum(map(len, output)) == sample(32) - width
    decoder.finish()
    expected = np.ones(sample(41), dtype=np.float32)
    fade = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, width))
    for i, index in enumerate((16, 32), 1):
        split = sample(index)
        expected[split - width:split] = i + fade
        expected[split:] = i + 1
    np.testing.assert_array_equal(np.concatenate(output), expected)
    assert [e["startSample"] for e in events] == [0, sample(16) - width, sample(32) - width]
    assert [e["overlapSamples"] for e in events] == [0, width, width]
    assert sum(e["samples"] for e in events) == len(expected)
    assert decoder.tail is None and decoder.source is None


def test_window_trace_measures_phase_cancellation_without_changing_samples():
    def render(observer):
        calls = 0
        frames = []
        def decode(tokens, cached, final, origin):
            nonlocal calls
            calls += 1
            x = np.arange(origin * 960, (origin + len(tokens)) * 960)
            wave = (np.sin(x * 2 * np.pi * 440 / 24000) * (-1)**calls).astype("float32")
            return wave, wave.view(Source)
        decoder = stream.WindowedPcm(16, 960, decode, frames.append, rate=1.0, window_observer=observer)
        for token in range(60):
            decoder.push(token)
        decoder.finish()
        return np.concatenate(frames)
    events = []
    np.testing.assert_array_equal(render(None), render(lambda **row: events.append(row)))
    assert events[0]["overlapSamples"] == 0
    assert all(row["lossDb"] > 3 for row in events[1:])
    assert events[-1]["final"]
    assert all(a["startSample"] + a["samples"] == b["startSample"] for a, b in zip(events, events[1:]))
