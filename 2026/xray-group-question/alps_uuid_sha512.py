#!/usr/bin/env python3
"""Search for a constrained UUIDv4 whose SHA-512 has N leading zero bits.

The digest input is the UUID's raw 16 bytes (uuid.UUID(...).bytes), not the
36-character ASCII representation.

UUID layout (prefix defaults to eb366895, suffix is required):
    <prefix>-xxxx-4xxx-[89ab]xxx-xxxx<suffix>
"""

from __future__ import annotations

import argparse
import hashlib
import math
import multiprocessing as mp
import os
import queue
import secrets
import sys
import time
import uuid
from itertools import repeat
from operator import add as concat
from struct import pack

SPACE_BITS = 58
SPACE = 1 << SPACE_BITS
SPACE_MASK = SPACE - 1
REPORT_INTERVAL = 1 << 16

# Bound descriptor, so the hot loop skips the per-object method lookup that
# `h.digest()` would do. Roughly 20% over an index-by-index byte comparison.
_DIGEST = type(hashlib.sha512()).digest

# The 16 low bits of UUID group 2 are the innermost counter. Precomputing their
# 6-byte message heads once turns the inner step into one bytes concatenation.
_HEADS_CACHE: dict[bytes, tuple[bytes, ...]] = {}


def message_heads(prefix: bytes) -> tuple[bytes, ...]:
    heads = _HEADS_CACHE.get(prefix)
    if heads is None:
        heads = tuple(prefix + pack(">H", i) for i in range(1 << 16))
        _HEADS_CACHE[prefix] = heads
    return heads


def digest_limit(bits: int) -> bytes:
    """Digests below this value have `bits` leading zero bits, and only those.

    Comparing whole bytes objects keeps the check inside CPython's memcmp
    instead of unpacking five separate byte indexes.
    """
    return (1 << (512 - bits)).to_bytes(64, "big")


def uuid_bytes(prefix: bytes, suffix: bytes, value: int) -> bytes:
    """Encode 58 variable bits, preserving the UUID version and variant bits."""
    group2 = value & 0xFFFF
    value >>= 16
    group3 = 0x4000 | (value & 0x0FFF)  # UUID version 4
    value >>= 12
    group4 = 0x8000 | (value & 0x3FFF)  # RFC 4122 variant: top bits are 10
    value >>= 14
    group5_prefix = value & 0xFFFF
    return prefix + pack(">HHHH", group2, group3, group4, group5_prefix) + suffix


def has_leading_zero_bits(digest: bytes, bits: int) -> bool:
    full_bytes, remaining_bits = divmod(bits, 8)
    if any(digest[:full_bytes]):
        return False
    if remaining_bits == 0:
        return True
    mask = (0xFF << (8 - remaining_bits)) & 0xFF
    return (digest[full_bytes] & mask) == 0


def worker(
    worker_id: int,
    worker_count: int,
    initial_offset: int,
    target_bits: int,
    prefix: bytes,
    suffix: bytes,
    stop_event: mp.synchronize.Event,
    result_queue: mp.queues.Queue,
    total_counter: mp.sharedctypes.Synchronized,
) -> None:
    """Search one large, disjoint region of the 58-bit candidate space."""
    partition_size = SPACE // worker_count
    start = (initial_offset + worker_id * partition_size) & SPACE_MASK

    heads = message_heads(prefix)
    limit = digest_limit(target_bits)
    sha512 = hashlib.sha512
    digest_of = _DIGEST
    is_set = stop_event.is_set

    # Everything above the low 16 bits changes only once per 65536 candidates,
    # so the tail is rebuilt in the outer loop and reused 65536 times.
    block = start >> 16
    block_count = SPACE >> 16
    local_count = 0

    while not is_set():
        value = (block << 16) & SPACE_MASK
        tail = uuid_bytes(prefix, suffix, value)[6:]

        # No per-candidate branch and no intermediate list: the whole block runs
        # inside C and only the best digest is compared. 65536 hashes, ~25 ms.
        messages = map(concat, heads, repeat(tail))
        if min(map(digest_of, map(sha512, messages))) < limit:
            for head in heads:
                message = head + tail
                digest = sha512(message).digest()
                if digest < limit:
                    with total_counter.get_lock():
                        total_counter.value += local_count
                    result_queue.put(
                        (str(uuid.UUID(bytes=message)), digest.hex())
                    )
                    stop_event.set()
                    return

        local_count += 1 << 16
        if local_count >= REPORT_INTERVAL:
            with total_counter.get_lock():
                total_counter.value += local_count
            local_count = 0

        block = (block + 1) % block_count


def parse_hex8(text: str) -> bytes:
    cleaned = text[2:] if text[:2].lower() == "0x" else text
    if len(cleaned) != 8:
        raise argparse.ArgumentTypeError(
            f"must be exactly 8 hex digits, got {text!r}"
        )
    try:
        return bytes.fromhex(cleaned)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"must be hex digits only, got {text!r}"
        ) from None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Find <prefix>-xxxx-4xxx-[89ab]xxx-xxxx<suffix> with a "
            "SHA-512 digest whose leading bits are zero."
        )
    )
    parser.add_argument(
        "--suffix",
        type=parse_hex8,
        required=True,
        help="last 4 UUID bytes as 8 hex digits (required)",
    )
    parser.add_argument(
        "--prefix",
        type=parse_hex8,
        default=bytes.fromhex("eb366895"),
        help="first 4 UUID bytes as 8 hex digits (default: eb366895)",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=max(1, os.cpu_count() or 1),
        help="number of worker processes (default: all reported CPU cores)",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=33,
        help="number of leading zero bits (default: 33; use 20 for a quick test)",
    )
    parser.add_argument(
        "--seed",
        type=lambda s: int(s, 0),
        default=None,
        help="optional reproducible 58-bit starting offset, e.g. 0x1234",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.jobs < 1:
        raise SystemExit("--jobs must be at least 1")
    if not 1 <= args.bits <= 512:
        raise SystemExit("--bits must be between 1 and 512")

    prefix: bytes = args.prefix
    suffix: bytes = args.suffix
    worker_count = args.jobs
    initial_offset = (
        secrets.randbits(SPACE_BITS) if args.seed is None else args.seed & SPACE_MASK
    )

    stop_event = mp.Event()
    result_queue = mp.Queue()
    total_counter = mp.Value("Q", 0)
    processes = [
        mp.Process(
            target=worker,
            args=(
                worker_id,
                worker_count,
                initial_offset,
                args.bits,
                prefix,
                suffix,
                stop_event,
                result_queue,
                total_counter,
            ),
            daemon=True,
        )
        for worker_id in range(worker_count)
    ]

    pattern = f"{prefix.hex()}-xxxx-4xxx-[89ab]xxx-xxxx{suffix.hex()}"
    print(f"UUID pattern : {pattern}")
    print("Hash input   : raw 16 UUID bytes")
    print(f"Target       : SHA-512 leading {args.bits} bits = 0")
    print(f"Workers      : {worker_count}")
    print(f"Start offset : 0x{initial_offset:015x}")
    print("Press Ctrl-C to stop.\n")

    start_time = time.monotonic()
    last_time = start_time
    last_count = 0

    for process in processes:
        process.start()

    result: tuple[str, str] | None = None
    try:
        while result is None:
            try:
                result = result_queue.get(timeout=2.0)
            except queue.Empty:
                now = time.monotonic()
                with total_counter.get_lock():
                    count = total_counter.value
                interval = max(now - last_time, 1e-9)
                rate = (count - last_count) / interval
                probability = -math.expm1(-count / (2**args.bits))
                print(
                    f"\rTried {count:,} | {rate:,.0f} hashes/s | "
                    f"success probability so far ~ {probability:.2%}",
                    end="",
                    flush=True,
                )
                last_time = now
                last_count = count

                if all(not process.is_alive() for process in processes):
                    raise RuntimeError("all worker processes exited unexpectedly")
    except KeyboardInterrupt:
        print("\nStopping...")
        stop_event.set()
        return 130
    finally:
        stop_event.set()
        for process in processes:
            process.join(timeout=3)
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()

    assert result is not None
    uuid_text, digest_hex = result
    candidate = uuid.UUID(uuid_text)
    digest = hashlib.sha512(candidate.bytes).digest()

    if candidate.version != 4 or candidate.variant != uuid.RFC_4122:
        raise RuntimeError("internal error: result is not an RFC 4122 UUIDv4")
    if candidate.bytes[:4] != prefix or candidate.bytes[-4:] != suffix:
        raise RuntimeError("internal error: fixed UUID fields do not match")
    if digest.hex() != digest_hex or not has_leading_zero_bits(digest, args.bits):
        raise RuntimeError("internal error: result failed SHA-512 verification")

    elapsed = time.monotonic() - start_time
    with total_counter.get_lock():
        count = total_counter.value

    print("\n\nFOUND")
    print(f"UUID         : {uuid_text}")
    print(f"SHA-512      : {digest_hex}")
    print(f"Leading bits : {''.join(f'{byte:08b}' for byte in digest[:5])[:args.bits]}")
    print(f"Attempts     : {count:,}")
    print(f"Elapsed      : {elapsed:.1f} s")
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    sys.exit(main())
