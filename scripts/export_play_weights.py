#!/usr/bin/env python3
"""Quantizes assets/ppo_weights_h256_duel.bin (PPO2 format) to compact
per-tensor int8 Q8 + float32 scales, base64-encoded for direct embedding in
play.html (zero external network fetches).

Binary layout of decoded base64 payload:
  - 6 x float32 little-endian scales (24 bytes): [AW1, AB1, AW2, AB2, AW3, AB3]
  - 74,244 x int8 quantized weights:
      AW1 [256 x 28], AB1 [256], AW2 [256 x 256], AB2 [256], AW3 [4 x 256], AB3 [4]
Total raw size: 74,268 bytes (~99 KB base64).
"""
import argparse
import base64
import math
import os
import re
import struct
import sys

PPO2_MAGIC = 0x50504F32


def load_ppo2(path: str):
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 16:
        raise ValueError(f"{path}: file too small ({len(data)} bytes)")
    magic, obs_dim, act_dim, hid = struct.unpack("<4I", data[:16])
    if magic != PPO2_MAGIC:
        raise ValueError(f"{path}: bad magic 0x{magic:08X} (expected 0x{PPO2_MAGIC:08X})")
    sizes = [hid * obs_dim, hid, hid * hid, hid, act_dim * hid, act_dim]
    total = sum(sizes)
    need = 16 + total * 4
    if len(data) < need:
        raise ValueError(f"{path}: truncated ({len(data)} < {need} bytes)")
    floats = struct.unpack(f"<{total}f", data[16:need])
    tensors = []
    off = 0
    for s in sizes:
        tensors.append(floats[off : off + s])
        off += s
    return obs_dim, act_dim, hid, tensors


def quantize_q8(tensors):
    scales = []
    q_bytes = bytearray()
    deq_tensors = []
    for t in tensors:
        mx = max((abs(x) for x in t), default=0.0)
        sc = (mx / 127.0) if mx > 1e-12 else 1.0
        # Pack/unpack scale as float32 so dequantization matches JS DataView.getFloat32
        sc_f32 = struct.unpack("<f", struct.pack("<f", sc))[0]
        scales.append(sc_f32)
        deq = []
        for x in t:
            q = int(round(x / sc_f32))
            if q > 127:
                q = 127
            elif q < -127:
                q = -127
            q_bytes.append(q & 0xFF)
            deq.append(q * sc_f32)
        deq_tensors.append(deq)
    payload = struct.pack(f"<{len(scales)}f", *scales) + bytes(q_bytes)
    b64 = base64.b64encode(payload).decode("ascii")
    return b64, scales, deq_tensors, len(payload)


def forward_actor(obs_dim, act_dim, hid, tensors, obs):
    w1, b1, w2, b2, w3, b3 = tensors
    h1 = [0.0] * hid
    for i in range(hid):
        acc = b1[i]
        row = i * obs_dim
        for j in range(obs_dim):
            acc += w1[row + j] * obs[j]
        h1[i] = math.tanh(acc)
    h2 = [0.0] * hid
    for i in range(hid):
        acc = b2[i]
        row = i * hid
        for j in range(hid):
            acc += w2[row + j] * h1[j]
        h2[i] = math.tanh(acc)
    out = [0.0] * act_dim
    for k in range(act_dim):
        acc = b3[k]
        row = k * hid
        for j in range(hid):
            acc += w3[row + j] * h2[j]
        out[k] = math.tanh(acc)
    return out


def sample_test_obs(obs_dim: int, count: int = 32):
    """Deterministic LCG test observations in realistic [-1.5, 1.5] ranges."""
    state = 0x12345678
    samples = []
    for s in range(count):
        obs = []
        for j in range(obs_dim):
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
            u = (state / 4294967296.0) * 2.0 - 1.0
            if j == obs_dim - 1:
                obs.append(1.0 if (s % 2 == 0) else 0.0)
            else:
                obs.append(u * 1.1)
        samples.append(obs)
    return samples


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--weights",
        default="assets/ppo_weights_h256_duel.bin",
        help="Input PPO2 weights binary",
    )
    ap.add_argument(
        "--patch",
        default="",
        help="Optional path to play.html to update PPO_DUEL_Q8_B64 in-place",
    )
    ap.add_argument(
        "--print-b64",
        action="store_true",
        help="Print the base64 payload to stdout",
    )
    args = ap.parse_args()

    obs_dim, act_dim, hid, tensors = load_ppo2(args.weights)
    b64, scales, deq_tensors, raw_len = quantize_q8(tensors)

    # Parity check between float32 and Q8 dequantized forward passes
    max_err = 0.0
    for obs in sample_test_obs(obs_dim, 32):
        y_fp = forward_actor(obs_dim, act_dim, hid, tensors, obs)
        y_q8 = forward_actor(obs_dim, act_dim, hid, deq_tensors, obs)
        for a, b in zip(y_fp, y_q8):
            err = abs(a - b)
            if err > max_err:
                max_err = err

    sys.stderr.write(
        f"Quantized {args.weights}: obs={obs_dim} act={act_dim} hid={hid} "
        f"params={sum(len(t) for t in tensors)} raw={raw_len}B b64={len(b64)}B "
        f"maxAbsErr={max_err:.6f}\n"
    )
    if max_err >= 0.05:
        raise RuntimeError(f"Q8 parity error too high: {max_err:.6f} >= 0.05")

    if args.patch:
        with open(args.patch, "r", encoding="utf-8") as f:
            html = f.read()
        pat = re.compile(r'const PPO_DUEL_Q8_B64 = "[^"]*";')
        if not pat.search(html):
            raise RuntimeError(f"{args.patch}: placeholder const PPO_DUEL_Q8_B64 not found")
        new_html = pat.sub(f'const PPO_DUEL_Q8_B64 = "{b64}";', html, count=1)
        with open(args.patch, "w", encoding="utf-8") as f:
            f.write(new_html)
        sys.stderr.write(f"Patched PPO_DUEL_Q8_B64 in {args.patch} ({os.path.getsize(args.patch)} bytes)\n")

    if args.print_b64:
        print(b64)


if __name__ == "__main__":
    main()
