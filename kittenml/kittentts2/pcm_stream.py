"""Bounded PCM delivery for the torch LM and the stock S3Gen decoder."""
import queue
import threading
import math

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
    blend_tokens = 2

    def __init__(self, block_tokens, hop, decode, send, rate=1.0):
        self.block_tokens = block_tokens
        self.hop = hop
        self.decode = decode
        self.send = send
        self.rate = validate_speaking_rate(rate)
        self.origin = 0
        self.tokens = []
        self.history = 0
        self.blend = None
        self.source = None
        self.emitted = False

    def push(self, token):
        self.tokens.append(token)
        if len(self.tokens) - self.history >= self.block_tokens + self.right:
            self._emit(self.block_tokens, final=False)

    def finish(self):
        if len(self.tokens) > self.history:
            self._emit(len(self.tokens) - self.history, final=True)

    def _emit(self, count, final):
        wave, source = self.decode(self.tokens, self.source, final, self.origin)
        # Round on one utterance clock. Rounding each window independently
        # drifts at fractional rates and misaligns the overlap source.
        def sample_at(index):
            return (round(2 * (self.origin + index) / self.rate) -
                    round(2 * self.origin / self.rate)) * (self.hop // 2)

        start = sample_at(self.history)
        stop = len(wave) if final else sample_at(self.history + count)
        blend_samples = sample_at(self.history + count + self.blend_tokens) - stop if not final else 0
        if wave.ndim != 1 or stop <= start or (not final and stop + blend_samples > len(wave)):
            raise RuntimeError("codec returned insufficient PCM for this token window")
        block = wave[start:stop].copy()
        if self.blend is not None:
            length = min(len(block), len(self.blend))
            fade = np.linspace(0.0, 1.0, length, dtype=np.float32)
            block[:length] = self.blend[:length] * (1.0 - fade) + block[:length] * fade
        self.send(block)
        self.emitted = True
        if not final:
            self.blend = wave[stop:stop + blend_samples].copy()
            discard = max(0, self.history + count - self.left)
            self.source = source[..., sample_at(discard):stop + blend_samples].clone()
            del self.tokens[:discard]
            self.history += count - discard
            self.origin += discard
