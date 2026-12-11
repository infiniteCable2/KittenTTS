"""Local benchmark for one complete, unsplit text. Uses only the supplied offline model and voice."""
import argparse
import hashlib
import json
import statistics
import struct
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from kittenml import KittenTTS


def measure(model, text, voice, mode, rate, block, seed):
    if str(model.device).startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    completed = []
    digest = hashlib.sha256()
    tokens = 0

    def remember(token):
        nonlocal tokens
        digest.update(struct.pack("<I", token))
        tokens += 1

    def timed_generation(*args, **kwargs):
        sink = args[-1] if hasattr(args[-1], "decoder") else None
        if sink:
            push = sink.decoder.push

            def track(token):
                remember(token)
                push(token)
            sink.decoder.push = track
        ids = original(*args, **kwargs)
        completed.append(time.perf_counter())
        if ids is not None:
            for token in ids:
                remember(token)
        return ids

    original = model._generate_tokens
    model._generate_tokens = timed_generation
    samples = []
    first = audible = tokens_at_first = None
    ready_samples = 0
    playout_delay = 0.0
    longest_gap = 0.0
    previous = None
    started = time.perf_counter()
    try:
        options = dict(voice=voice, preset="stable", normalize=False,
                       advanced={"chunk_chars": 0, "chunk_min_chars": 0, "seed": seed})
        output = (model.generate_stream(text, **options) if mode == "sdk-segment" else
                  model.generate_pcm_stream(text, **options, block_tokens=block, speaking_rate=rate))
        try:
            for frame in output:
                now = time.perf_counter()
                # Earliest playback start for which all observed frames would
                # arrive on time. Excludes network, player and audio-device delay.
                playout_delay = max(playout_delay, now - started - ready_samples / model.sample_rate)
                ready_samples += len(frame)
                if previous is not None:
                    longest_gap = max(longest_gap, now - previous)
                previous = now
                if first is None:
                    first = now
                    tokens_at_first = tokens
                if audible is None and np.max(np.abs(frame)) > 10 ** (-50 / 20):
                    audible = now
                samples.append(frame)
        finally:
            output.close()
    finally:
        model._generate_tokens = original
    stopped = time.perf_counter()
    if not samples or audible is None or len(completed) != 1:
        raise RuntimeError("expected one LM generation with audible PCM")
    wave = np.concatenate(samples)
    if wave.ndim != 1 or not np.isfinite(wave).all():
        raise RuntimeError("invalid PCM")
    duration = len(wave) / model.sample_rate
    return wave, dict(mode=mode, rate=rate, block_tokens=block, sample_rate=model.sample_rate,
                      first_pcm_s=first-started, first_audible_frame_s=audible-started,
                      playout_start_s=playout_delay, extra_buffer_s=playout_delay-(first-started),
                      longest_frame_gap_s=longest_gap,
                      first_before_lm_return=first < completed[0], tokens_at_first=tokens_at_first,
                      first_before_last_token=tokens_at_first < tokens, frames=len(samples),
                      audio_s=duration, wall_s=stopped-started, rtf=(stopped-started)/duration,
                      audio_tokens=tokens, token_sha256=digest.hexdigest(),
                      peak_gpu_mib=(torch.cuda.max_memory_allocated() / 2**20
                                    if str(model.device).startswith("cuda") else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voice", default="Bruno")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--text", default="The sun is rising over the garden. We can hear the birds in the trees.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model = KittenTTS(args.model, cache_dir=args.cache, device=args.device,
                      backend="torch", decoder="default", weights="packed")
    print(json.dumps({"load_s": time.perf_counter()-t0, "device": str(model.device),
                      "torch": torch.__version__}), flush=True)
    configs = [("sdk-segment", 1.0, 16), ("pcm", 1.0, 16), ("pcm", 1.0, 32),
               ("pcm", 1.2, 16), ("pcm", 0.9, 16)]
    with (args.output / "measurements.jsonl").open("x") as log:
        for i in range(args.runs + 1):
            # First pass warms each path. Rotate starting order across measured runs.
            for mode, rate, block in configs[i % len(configs):] + configs[:i % len(configs)]:
                wave, result = measure(model, args.text, args.voice, mode, rate, block, 42)
                result["iteration"] = i
                print(json.dumps(result), file=log, flush=True)
                print(json.dumps(result), flush=True)
                if i == 1:
                    sf.write(args.output / f"{mode}-{rate}-{block}.wav", wave, model.sample_rate)
    rows = [json.loads(line) for line in (args.output / "measurements.jsonl").read_text().splitlines()]
    for mode, rate, block in configs:
        group = [r for r in rows if r["iteration"] and (r["mode"], r["rate"], r["block_tokens"]) == (mode, rate, block)]
        print(json.dumps({"mode": mode, "rate": rate, "block": block, "n": len(group),
                          "median": {k: statistics.median(r[k] for r in group)
                                     for k in ("first_pcm_s", "first_audible_frame_s", "wall_s", "rtf")}}))


if __name__ == "__main__":
    main()
