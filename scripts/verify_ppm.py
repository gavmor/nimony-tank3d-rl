#!/usr/bin/env python3
"""Validate binary Netpbm P6 PPM screenshots from offscreen GPU smoke renders.

Verifies:
  1. Valid P6 header (magic, comments/whitespace, width, height, maxval == 255)
  2. Expected dimensions when --width / --height are provided
  3. Exact raster byte length (width * height * 3, neither truncated nor oversized)
  4. Non-black RGB channels (each R/G/B channel has non-zero energy)
  5. Non-blank / non-uniform content (pixel variance & distinct RGB colors)

Pure Python stdlib; includes --self-test for automated negative/positive checks.
"""

from __future__ import annotations

import argparse
from collections import Counter
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from typing import Tuple


@dataclass
class ChannelStats:
    minimum: int
    maximum: int
    mean: float
    stddev: float
    nonzero_ratio: float


@dataclass
class PpmReport:
    width: int
    height: int
    maxval: int
    header_bytes: int
    payload_bytes: int
    r: ChannelStats
    g: ChannelStats
    b: ChannelStats
    sampled_unique_colors: int


class PpmValidationError(ValueError):
    """Raised when a PPM file fails structural or content validation."""


def _is_ws(byte_val: int) -> bool:
    return byte_val in (9, 10, 11, 12, 13, 32)


def parse_p6_header(data: bytes) -> Tuple[int, int, int, int]:
    """Parse a P6 header strictly per Netpbm spec.

    Returns (width, height, maxval, payload_offset).
    """
    n = len(data)
    if n == 0:
        raise PpmValidationError("file is empty (0 bytes)")

    pos = 0
    tokens = []

    while len(tokens) < 4:
        # Skip whitespace and '#' comments before each token.
        while pos < n:
            b = data[pos]
            if _is_ws(b):
                pos += 1
            elif b == ord("#"):
                nl = data.find(b"\n", pos)
                if nl == -1:
                    raise PpmValidationError("unterminated comment in PPM header")
                pos = nl + 1
            else:
                break

        if pos >= n:
            raise PpmValidationError(
                f"incomplete PPM header (parsed {len(tokens)}/4 header tokens)"
            )

        start = pos
        while pos < n and not _is_ws(data[pos]) and data[pos] != ord("#"):
            pos += 1
        tokens.append(data[start:pos])

        if len(tokens) == 1 and tokens[0] != b"P6":
            magic_repr = tokens[0][:16].decode("ascii", errors="replace")
            raise PpmValidationError(f"expected P6 magic, got {magic_repr!r}")

    # Netpbm P6 requires exactly one whitespace byte after maxval before raw RGB bytes.
    if pos >= n or not _is_ws(data[pos]):
        raise PpmValidationError("missing single whitespace separator after maxval")
    payload_offset = pos + 1

    try:
        width = int(tokens[1].decode("ascii"))
        height = int(tokens[2].decode("ascii"))
        maxval = int(tokens[3].decode("ascii"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise PpmValidationError(
            f"non-integer header fields: {tokens[1:]!r}"
        ) from exc

    if width <= 0 or height <= 0:
        raise PpmValidationError(f"invalid dimensions: {width}x{height}")
    if maxval <= 0 or maxval > 65535:
        raise PpmValidationError(f"invalid maxval: {maxval}")

    return width, height, maxval, payload_offset


def _channel_stats(channel_bytes: bytes) -> ChannelStats:
    total = len(channel_bytes)
    hist = Counter(channel_bytes)
    minimum = min(hist)
    maximum = max(hist)
    sum_x = sum(v * c for v, c in hist.items())
    mean = sum_x / total
    var = sum(((v - mean) ** 2) * c for v, c in hist.items()) / total
    nonzero = total - hist.get(0, 0)
    return ChannelStats(
        minimum=minimum,
        maximum=maximum,
        mean=mean,
        stddev=math.sqrt(var),
        nonzero_ratio=nonzero / total,
    )


def _sample_unique_colors(payload: bytes, num_pixels: int, max_samples: int = 20000) -> int:
    step = max(1, num_pixels // max_samples)
    mv = memoryview(payload)
    seen = set()
    for idx in range(0, num_pixels, step):
        off = idx * 3
        seen.add(bytes(mv[off : off + 3]))
    return len(seen)


def validate_ppm_bytes(
    data: bytes,
    *,
    expected_width: int | None = None,
    expected_height: int | None = None,
    expected_maxval: int = 255,
    min_stddev: float = 2.0,
    min_channel_mean: float = 1.0,
    min_nonzero_ratio: float = 0.01,
    min_unique_colors: int = 16,
) -> PpmReport:
    width, height, maxval, payload_offset = parse_p6_header(data)

    if maxval != expected_maxval:
        raise PpmValidationError(
            f"expected maxval={expected_maxval}, got {maxval}"
        )
    if expected_width is not None and width != expected_width:
        raise PpmValidationError(
            f"expected width={expected_width}, got {width}"
        )
    if expected_height is not None and height != expected_height:
        raise PpmValidationError(
            f"expected height={expected_height}, got {height}"
        )

    payload = data[payload_offset:]
    expected_bytes = width * height * 3
    if len(payload) != expected_bytes:
        raise PpmValidationError(
            f"payload byte length mismatch for {width}x{height} P6: "
            f"got {len(payload)} bytes, expected {expected_bytes} bytes"
        )

    r_stats = _channel_stats(payload[0::3])
    g_stats = _channel_stats(payload[1::3])
    b_stats = _channel_stats(payload[2::3])
    unique_colors = _sample_unique_colors(payload, width * height)

    # Check non-black RGB channels.
    for ch_name, st in (("R", r_stats), ("G", g_stats), ("B", b_stats)):
        if st.maximum == 0:
            raise PpmValidationError(
                f"channel {ch_name} is completely black (all zeros)"
            )
        if st.mean < min_channel_mean:
            raise PpmValidationError(
                f"channel {ch_name} mean too low ({st.mean:.3f} < {min_channel_mean:.3f})"
            )
        if st.nonzero_ratio < min_nonzero_ratio:
            raise PpmValidationError(
                f"channel {ch_name} non-zero pixel ratio too low "
                f"({st.nonzero_ratio:.4f} < {min_nonzero_ratio:.4f})"
            )

    # Check non-uniform / non-blank pixel variance.
    rms_stddev = math.sqrt(
        (r_stats.stddev ** 2 + g_stats.stddev ** 2 + b_stats.stddev ** 2) / 3.0
    )
    if rms_stddev < min_stddev:
        raise PpmValidationError(
            f"image appears blank/uniform: RGB RMS stddev={rms_stddev:.3f} "
            f"< {min_stddev:.3f} (R={r_stats.stddev:.2f}, G={g_stats.stddev:.2f}, B={b_stats.stddev:.2f})"
        )

    if unique_colors < min_unique_colors:
        raise PpmValidationError(
            f"image has too few distinct RGB colors ({unique_colors} < {min_unique_colors})"
        )

    return PpmReport(
        width=width,
        height=height,
        maxval=maxval,
        header_bytes=payload_offset,
        payload_bytes=len(payload),
        r=r_stats,
        g=g_stats,
        b=b_stats,
        sampled_unique_colors=unique_colors,
    )


def validate_ppm_file(path: str, **kwargs) -> PpmReport:
    if not os.path.isfile(path):
        raise PpmValidationError(f"file not found: {path}")
    with open(path, "rb") as f:
        data = f.read()
    return validate_ppm_bytes(data, **kwargs)


def _make_gradient_ppm(w: int, h: int, *, header_comment: bool = False, first_byte: int | None = None) -> bytes:
    header = f"P6\n# synthetic test\n{w} {h}\n255\n" if header_comment else f"P6\n{w} {h}\n255\n"
    buf = bytearray()
    for y in range(h):
        for x in range(w):
            r = (x * 255) // max(1, w - 1)
            g = (y * 255) // max(1, h - 1)
            b = ((x + y) * 255) // max(1, w + h - 2)
            buf.extend((r, g, b))
    if first_byte is not None and len(buf) >= 3:
        buf[0] = first_byte
    return header.encode("ascii") + bytes(buf)


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="verify_ppm_selftest_") as tmp:
        def write_case(name: str, content: bytes) -> str:
            p = os.path.join(tmp, name)
            with open(p, "wb") as f:
                f.write(content)
            return p

        # Positive cases
        good = write_case("good.ppm", _make_gradient_ppm(64, 48))
        rep = validate_ppm_file(good, expected_width=64, expected_height=48)
        assert rep.width == 64 and rep.height == 48 and rep.payload_bytes == 64 * 48 * 3

        # Positive case with comment and leading whitespace byte (0x20) in raw RGB data
        good_ws = write_case(
            "good_comment_ws.ppm",
            _make_gradient_ppm(64, 48, header_comment=True, first_byte=0x20),
        )
        rep2 = validate_ppm_file(good_ws, expected_width=64, expected_height=48)
        assert rep2.payload_bytes == 64 * 48 * 3

        # Negative cases: (label, path, kwargs, expected_substring)
        neg_cases = [
            ("missing_file", os.path.join(tmp, "nope.ppm"), {}, "file not found"),
            ("empty_file", write_case("empty.ppm", b""), {}, "empty"),
            ("bad_magic_p3", write_case("p3.ppm", b"P3\n2 2\n255\n0 0 0\n"), {}, "expected P6 magic"),
            ("bad_maxval", write_case("maxval.ppm", b"P6\n2 2\n100\n" + bytes(12)), {}, "expected maxval=255"),
            (
                "wrong_dims",
                good,
                {"expected_width": 1280, "expected_height": 720},
                "expected width=1280",
            ),
            (
                "truncated_payload",
                write_case("trunc.ppm", _make_gradient_ppm(32, 32)[:-1]),
                {"expected_width": 32, "expected_height": 32},
                "payload byte length mismatch",
            ),
            (
                "oversized_payload",
                write_case("over.ppm", _make_gradient_ppm(32, 32) + b"\x00"),
                {"expected_width": 32, "expected_height": 32},
                "payload byte length mismatch",
            ),
            (
                "all_black",
                write_case("black.ppm", b"P6\n32 32\n255\n" + bytes(32 * 32 * 3)),
                {"expected_width": 32, "expected_height": 32},
                "completely black",
            ),
            (
                "uniform_clear_color",
                write_case("solid.ppm", b"P6\n32 32\n255\n" + bytes([20, 31, 46]) * (32 * 32)),
                {"expected_width": 32, "expected_height": 32},
                "blank/uniform",
            ),
            (
                "dead_red_channel",
                write_case(
                    "dead_r.ppm",
                    b"P6\n32 32\n255\n"
                    + bytes(
                        b
                        for y in range(32)
                        for x in range(32)
                        for b in (0, (x * 8) % 256, (y * 8) % 256)
                    ),
                ),
                {"expected_width": 32, "expected_height": 32},
                "channel R is completely black",
            ),
        ]

        for label, path, kwargs, expected_sub in neg_cases:
            try:
                validate_ppm_file(path, **kwargs)
            except PpmValidationError as exc:
                msg = str(exc)
                if expected_sub not in msg:
                    print(
                        f"SELF-TEST FAIL [{label}]: expected {expected_sub!r} in error, got {msg!r}",
                        file=sys.stderr,
                    )
                    return 1
            else:
                print(
                    f"SELF-TEST FAIL [{label}]: unexpectedly passed validation",
                    file=sys.stderr,
                )
                return 1

    print(
        f"verify_ppm.py --self-test PASSED "
        f"(2 positive cases + {len(neg_cases)} negative cases verified)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate binary P6 PPM render output (header, exact size, RGB channels, variance)."
    )
    parser.add_argument("ppm_path", nargs="?", help="Path to P6 .ppm file to validate")
    parser.add_argument("--width", type=int, default=None, help="Expected image width in pixels")
    parser.add_argument("--height", type=int, default=None, help="Expected image height in pixels")
    parser.add_argument("--maxval", type=int, default=255, help="Expected PPM maxval (default: 255)")
    parser.add_argument(
        "--min-stddev",
        type=float,
        default=2.0,
        help="Minimum RGB RMS pixel stddev to reject blank/uniform images (default: 2.0)",
    )
    parser.add_argument(
        "--min-channel-mean",
        type=float,
        default=1.0,
        help="Minimum mean value per RGB channel (default: 1.0)",
    )
    parser.add_argument(
        "--min-nonzero-ratio",
        type=float,
        default=0.01,
        help="Minimum fraction of non-zero pixels per RGB channel (default: 0.01)",
    )
    parser.add_argument(
        "--min-unique-colors",
        type=int,
        default=16,
        help="Minimum sampled distinct RGB triples (default: 16)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in positive and negative unit tests and exit",
    )

    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if not args.ppm_path:
        parser.error("ppm_path is required unless --self-test is given")

    try:
        rep = validate_ppm_file(
            args.ppm_path,
            expected_width=args.width,
            expected_height=args.height,
            expected_maxval=args.maxval,
            min_stddev=args.min_stddev,
            min_channel_mean=args.min_channel_mean,
            min_nonzero_ratio=args.min_nonzero_ratio,
            min_unique_colors=args.min_unique_colors,
        )
    except PpmValidationError as exc:
        print(f"ERROR: {args.ppm_path}: {exc}", file=sys.stderr)
        return 1

    print(
        f"PPM OK: {args.ppm_path} ({rep.width}x{rep.height} P6 maxval={rep.maxval}, "
        f"{rep.payload_bytes} RGB bytes | "
        f"R mean={rep.r.mean:.1f} std={rep.r.stddev:.1f}, "
        f"G mean={rep.g.mean:.1f} std={rep.g.stddev:.1f}, "
        f"B mean={rep.b.mean:.1f} std={rep.b.stddev:.1f} | "
        f"unique_colors>={rep.sampled_unique_colors})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
