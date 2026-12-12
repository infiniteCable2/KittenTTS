"""Bounded PCM delivery for the torch LM and the stock S3Gen decoder."""
import queue
import threading
import math
from time import monotonic

import numpy as np


def validate_speaking_rate(rate):
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or not 0.75 <= rate <= 1.5:
        raise ValueError("speaking_rate must be a finite number between 0.75 and 1.5")
    return float(rate)


class StreamClosed(Exception):
    """The consumer closed its generator."""


def pcm_from_producer(produce):
    """Run synthesis on one thread. A stopped reader can hold one queued block."""
    output = queue.Queue(maxsize=1)
    closed = threading.Event()
    end = object()
    errors = []

    def send(item):
        while not closed.is_set():
            try:
                output.put(item, timeout=0.05)
                return
            except queue.Full:
                pass
        raise StreamClosed()

    def checkpoint():
        if closed.is_set():
            raise StreamClosed()

    def run():
        try:
            produce(send, checkpoint)
        except StreamClosed:
            pass
        except BaseException as exc:
            errors.append(exc)
        finally:
            if not closed.is_set():
                try:
                    send(end)
                except StreamClosed:
                    pass

    worker = threading.Thread(target=run, name="kitten-pcm")
    worker.start()
    try:
        while True:
            item = output.get()
            if item is end:
                if errors:
                    raise errors[0]
                return
            yield item
    finally:
        closed.set()
        worker.join()


class CodecTokenSink:
    """Hugging Face sends the complete (reference-bearing) prompt first."""
    def __init__(self, token_map, decoder, checkpoint):
        self.low = token_map.audio_id_base
        self.high = token_map.audio_id_end
        self.decoder = decoder
        self.checkpoint = checkpoint
        self.prompt = True

    def put(self, ids):
        self.checkpoint()
        if self.prompt:
            self.prompt = False
            return
        for token in ids.reshape(-1).tolist():
            if self.low <= token < self.high:
                self.decoder.push(token - self.low)

    def end(self):
        # The owner flushes exactly once, only after a successful generate().
        pass


class WindowedPcm:
    """Commit each sample once, retaining left context, right lookahead and a short blend."""
    left = 8
    right = 6

    def __init__(self, block_tokens, hop, decode, send, rate=1.0, *, playout_seconds=None, clock=monotonic, window_observer=None):
        self.block_tokens = block_tokens
        self.initial_tokens = block_tokens
        self.playout_seconds = playout_seconds
        self.clock = clock
        self.window_started = clock()
        self.seconds_per_token = None
        self.hop = hop
        self.decode = decode
        self.send = send
        self.rate = validate_speaking_rate(rate)
        self.origin = 0
        self.tokens = []
        self.history = 0
        self.tail = None
        # At 25 codec tokens/s, one eighth of a hop is 5 ms (120 samples at 24 kHz).
        self.fade = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, hop // 8))
        self.source = None
        self.emitted = False
        self.window_observer = window_observer

    def push(self, token):
        self.tokens.append(token)
        available = len(self.tokens) - self.history - self.right
        if self.playout_seconds is not None and available >= self.initial_tokens and self.emitted:
            maximum = max(self.initial_tokens, min(32, 2 * self.initial_tokens))
            remaining = max(0, maximum - available)
            # Include decoder time even when every required token is ready.
            required = (remaining + self.right) * self.seconds_per_token
            margin = 0.15 if self.block_tokens == maximum else 0.35
            self.block_tokens = maximum if self.playout_seconds() > required + margin else max(self.initial_tokens, available)
        if available >= self.block_tokens:
            self._emit(self.block_tokens, final=False)
            if self.playout_seconds is not None:
                now = self.clock()
                cost = (now - self.window_started) / self.block_tokens
                self.seconds_per_token = max(cost, 0.85 * (self.seconds_per_token or cost))
                self.window_started = now

    def finish(self):
        if len(self.tokens) > self.history:
            self._emit(len(self.tokens) - self.history, final=True)

    def _emit(self, count, final):
        started = self.clock() if self.window_observer is not None else None
        wave, source = self.decode(self.tokens, self.source, final, self.origin)
        decode_ms = round((self.clock() - started) * 1000, 2) if started is not None else None
        # Round on one utterance clock. Rounding each window independently
        # drifts at fractional rates and misaligns the overlap source.
        def sample_at(index):
            return (round(2 * (self.origin + index) / self.rate) -
                    round(2 * self.origin / self.rate)) * (self.hop // 2)

        start = sample_at(self.history)
        stop = len(wave) if final else sample_at(self.history + count)
        # Delay only the last 5 ms of committed audio. The next decode renders
        # this same interval as left history. Its right lookahead is context only.
        hold = 0 if final else len(self.fade)
        overlap = len(self.tail) if self.tail is not None else 0
        if wave.ndim != 1 or start < overlap or stop > len(wave) or stop - start <= hold:
            raise RuntimeError("codec returned insufficient PCM for this token window")
        block = wave[start - overlap:stop - hold].copy()
        if overlap:
            block[:overlap] = self.tail * (1 - self.fade) + block[:overlap] * self.fade
        if self.window_observer is not None:
            try:
                self._observe_window(block, wave, start, count, final, decode_ms)
            except Exception:
                # The diagnostic sink must never break delivery of valid audio.
                self.window_observer = None
        self.send(block)
        self.emitted = True
        if final:
            self.tail = None
            self.source = None
            return
        self.tail = wave[stop - hold:stop].copy()
        discard = max(0, self.history + count - self.left)
        # Keep the vocoder excitation for left history only, including the tail.
        self.source = source[..., sample_at(discard):stop].clone()
        del self.tokens[:discard]
        self.history += count - discard
        self.origin += discard

    def _observe_window(self, block, wave, start, count, final, decode_ms):
        overlap = len(self.tail) if self.tail is not None else 0
        metrics = {}
        if overlap >= 16:
            # Centre of the crossfade relative to a coherent in-phase mix.
            mid = slice(overlap // 4, 3 * overlap // 4)
            taper = np.hanning(len(block[:overlap][mid]))
            before = self.tail[mid]
            after = wave[start - overlap:start][mid]
            fade = self.fade
            left = np.fft.rfft(before * (1 - fade[mid]) * taper)
            right = np.fft.rfft(after * fade[mid] * taper)
            freq = np.fft.rfftfreq(len(taper), 1 / (25 * self.hop))
            band = (freq >= 200) & (freq <= 4000)
            power = np.sum(np.abs(left[band] + right[band]) ** 2)
            coherent = np.sum((np.abs(left[band]) + np.abs(right[band])) ** 2)
            metrics["lossDb"] = round(float(10 * np.log10((coherent + 1e-18) / (power + 1e-18))), 2)
            metrics["levelDbfs"] = round(float(10 * np.log10(1e-15 + np.mean((before**2 + after**2) / 2))), 2)
        self.window_observer(
            startSample=round(2 * (self.origin + self.history) / self.rate) * (self.hop // 2) - overlap,
            samples=len(block), overlapSamples=overlap, tokens=count, final=final,
            decodeMs=decode_ms, **metrics,
        )
