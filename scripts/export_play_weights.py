#!/usr/bin/env python3
"""Quantizes Nimony PPO actor weights to compact per-tensor int8 Q8 + float32
scales, base64-encoded for direct embedding in play.html (zero external fetches).

Supported input formats:
  1. Versioned PPO2 duel actor (assets/ppo_weights_h256_duel.bin):
     - Header: 4 x uint32 LE [magic=0x50504F32, obs_dim=28, act_dim=4, hid=256]
     - Body:   74,244 x float32 actor tensors [AW1, AB1, AW2, AB2, AW3, AB3]
     - Q8 raw: 24 B scales + 74,244 B int8 = 74,268 B (99,024 B base64)
     - Target: PPO_DUEL_Q8_B64

  2. Legacy headerless solo actor-critic (assets/ppo_weights_h48.bin, 27,860 B):
     - Layout matches train_ppo.nim:Params and ppo_policy.nim:loadLegacyBody:
       actor [AW1, AB1, AW2, AB2, AW3, AB3] (3,506 floats) + logStd (2) + critic (3,457)
     - Q8 raw: 24 B scales + 3,506 B int8 = 3,530 B (4,708 B base64)
     - Target: PPO_ACTOR_Q8_B64
"""
import argparse
import base64
import json
import math
import os
import re
import struct
import sys

PPO2_MAGIC = 0x50504F32
LEGACY_OBS_DIM = 21
LEGACY_ACT_DIM = 2
LEGACY_SUPPORTED_HIDS = (48, 256)
CONST_NAMES = {
    "duel": "PPO_DUEL_Q8_B64",
    "solo": "PPO_ACTOR_Q8_B64",
}


def expected_legacy_param_count(hid: int) -> int:
    """Matches ppo_policy.nim:expectedParamCount(hid)."""
    actor_n = (
        hid * LEGACY_OBS_DIM
        + hid
        + hid * hid
        + hid
        + LEGACY_ACT_DIM * hid
        + LEGACY_ACT_DIM
        + LEGACY_ACT_DIM  # logStd
    )
    critic_n = hid * LEGACY_OBS_DIM + hid + hid * hid + hid + hid + 1
    return actor_n + critic_n


def _validate_finite(floats, path: str) -> None:
    for idx, val in enumerate(floats):
        if not math.isfinite(val):
            raise ValueError(f"{path}: non-finite weight at float index {idx} ({val!r})")


def _slice_actor_tensors(floats, obs_dim: int, act_dim: int, hid: int):
    sizes = [hid * obs_dim, hid, hid * hid, hid, act_dim * hid, act_dim]
    tensors = []
    off = 0
    for s in sizes:
        tensors.append(floats[off : off + s])
        off += s
    return tensors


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
    _validate_finite(floats, path)
    return obs_dim, act_dim, hid, _slice_actor_tensors(floats, obs_dim, act_dim, hid)


def load_legacy_solo(path: str):
    """Loads legacy headerless solo actor weights (matches ppo_policy.nim:loadLegacyBody)."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) >= 4 and struct.unpack("<I", data[:4])[0] == PPO2_MAGIC:
        raise ValueError(f"{path}: has PPO2 header; use PPO2 format instead of legacy")
    hid = 0
    for candidate in LEGACY_SUPPORTED_HIDS:
        if len(data) == expected_legacy_param_count(candidate) * 4:
            hid = candidate
            break
    if hid == 0:
        expected_str = ", ".join(
            f"hid={h}: {expected_legacy_param_count(h) * 4}B" for h in LEGACY_SUPPORTED_HIDS
        )
        raise ValueError(
            f"{path}: unrecognized legacy weights size {len(data)}B (expected {expected_str})"
        )
    all_floats = struct.unpack(f"<{len(data) // 4}f", data)
    _validate_finite(all_floats, path)
    tensors = _slice_actor_tensors(all_floats, LEGACY_OBS_DIM, LEGACY_ACT_DIM, hid)
    return LEGACY_OBS_DIM, LEGACY_ACT_DIM, hid, tensors


def load_weights(path: str, fmt: str = "auto"):
    if fmt == "ppo2":
        obs_dim, act_dim, hid, tensors = load_ppo2(path)
        return "ppo2", obs_dim, act_dim, hid, tensors
    if fmt == "legacy":
        obs_dim, act_dim, hid, tensors = load_legacy_solo(path)
        return "legacy", obs_dim, act_dim, hid, tensors
    if fmt != "auto":
        raise ValueError(f"unsupported format: {fmt}")
    with open(path, "rb") as f:
        head = f.read(4)
    if len(head) == 4 and struct.unpack("<I", head)[0] == PPO2_MAGIC:
        obs_dim, act_dim, hid, tensors = load_ppo2(path)
        return "ppo2", obs_dim, act_dim, hid, tensors
    obs_dim, act_dim, hid, tensors = load_legacy_solo(path)
    return "legacy", obs_dim, act_dim, hid, tensors


def resolve_target_const(target: str, fmt_detected: str, obs_dim: int, act_dim: int, hid: int) -> str:
    if target in CONST_NAMES:
        return CONST_NAMES[target]
    if target != "auto":
        raise ValueError(f"unsupported target: {target}")
    if fmt_detected == "ppo2" and (obs_dim, act_dim, hid) == (28, 4, 256):
        return CONST_NAMES["duel"]
    if fmt_detected == "legacy" and (obs_dim, act_dim, hid) == (21, 2, 48):
        return CONST_NAMES["solo"]
    raise ValueError(
        f"cannot infer play.html constant for format={fmt_detected} "
        f"(obs={obs_dim}, act={act_dim}, hid={hid}); specify --target duel|solo"
    )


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


def extract_embedded_b64(html: str, const_name: str) -> str:
    pat = re.compile(rf'const\s+{re.escape(const_name)}\s*=\s*"([^"]*)";')
    m = pat.search(html)
    if not m:
        raise RuntimeError(f"constant {const_name} not found in HTML")
    return m.group(1)


def check_embedded_payload(html_path: str, const_name: str, expected_b64: str) -> None:
    with open(html_path, "r", encoding="utf-8") as f:
        html = f.read()
    embedded_b64 = extract_embedded_b64(html, const_name)
    if embedded_b64 == expected_b64:
        return
    try:
        emb_raw = base64.b64decode(embedded_b64, validate=True)
    except Exception as exc:
        raise RuntimeError(
            f"{html_path}: {const_name} mismatch and invalid base64 ({exc})"
        ) from exc
    exp_raw = base64.b64decode(expected_b64)
    first_diff = -1
    for i, (a, b) in enumerate(zip(emb_raw, exp_raw)):
        if a != b:
            first_diff = i
            break
    if first_diff < 0 and len(emb_raw) != len(exp_raw):
        first_diff = min(len(emb_raw), len(exp_raw))
    raise RuntimeError(
        f"{html_path}: {const_name} differs from regenerated Q8 payload "
        f"(embedded={len(emb_raw)}B/{len(embedded_b64)}b64, "
        f"regenerated={len(exp_raw)}B/{len(expected_b64)}b64, "
        f"firstDiffByte={first_diff})"
    )


def patch_embedded_payload(html_path: str, const_name: str, b64: str) -> None:
    with open(html_path, "r", encoding="utf-8") as f:
        html = f.read()
    pat = re.compile(rf'const {re.escape(const_name)} = "[^"]*";')
    if not pat.search(html):
        raise RuntimeError(f"{html_path}: placeholder const {const_name} not found")
    new_html = pat.sub(f'const {const_name} = "{b64}";', html, count=1)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(new_html)
    sys.stderr.write(
        f"Patched {const_name} in {html_path} ({os.path.getsize(html_path)} bytes)\n"
    )


def process_weights(
    weights_path: str,
    fmt: str = "auto",
    target: str = "auto",
    check_path: str = "",
    patch_path: str = "",
    obs_count: int = 32,
):
    fmt_detected, obs_dim, act_dim, hid, tensors = load_weights(weights_path, fmt=fmt)
    const_name = resolve_target_const(target, fmt_detected, obs_dim, act_dim, hid)
    b64, scales, deq_tensors, raw_len = quantize_q8(tensors)

    samples = sample_test_obs(obs_dim, obs_count)
    y_fp_list = []
    y_q8_list = []
    max_err = 0.0
    for obs in samples:
        y_fp = forward_actor(obs_dim, act_dim, hid, tensors, obs)
        y_q8 = forward_actor(obs_dim, act_dim, hid, deq_tensors, obs)
        y_fp_list.append(y_fp)
        y_q8_list.append(y_q8)
        for a, b in zip(y_fp, y_q8):
            err = abs(a - b)
            if err > max_err:
                max_err = err

    sys.stderr.write(
        f"Quantized {weights_path} [{fmt_detected}->{const_name}]: "
        f"obs={obs_dim} act={act_dim} hid={hid} "
        f"params={sum(len(t) for t in tensors)} raw={raw_len}B b64={len(b64)}B "
        f"maxAbsErr={max_err:.6f}\n"
    )
    if max_err >= 0.05:
        raise RuntimeError(f"Q8 parity error too high: {max_err:.6f} >= 0.05")

    if check_path:
        check_embedded_payload(check_path, const_name, b64)
        sys.stderr.write(f"Verified {const_name} in {check_path}: EXACT MATCH ({raw_len}B)\n")

    if patch_path:
        patch_embedded_payload(patch_path, const_name, b64)

    return {
        "weights": weights_path,
        "format": fmt_detected,
        "const_name": const_name,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "hid": hid,
        "raw_len": raw_len,
        "b64_len": len(b64),
        "b64": b64,
        "scales": scales,
        "max_fp_q8_err": max_err,
        "obs": samples,
        "y_fp": y_fp_list,
        "y_q8": y_q8_list,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--weights",
        default="assets/ppo_weights_h256_duel.bin",
        help="Input PPO2 or legacy headerless solo weights binary",
    )
    ap.add_argument(
        "--format",
        choices=("auto", "ppo2", "legacy"),
        default="auto",
        help="Input weight binary format (default: auto-detect PPO2 vs legacy solo)",
    )
    ap.add_argument(
        "--target",
        choices=("auto", "duel", "solo"),
        default="auto",
        help="Target JS constant in play.html (auto, duel=PPO_DUEL_Q8_B64, solo=PPO_ACTOR_Q8_B64)",
    )
    ap.add_argument(
        "--check",
        default="",
        help="Non-mutating check: verify embedded constant in play.html matches regenerated Q8",
    )
    ap.add_argument(
        "--check-all",
        default="",
        help="Non-mutating check of BOTH duel (H256) and solo (H48) embedded constants in play.html",
    )
    ap.add_argument(
        "--duel-weights",
        default="assets/ppo_weights_h256_duel.bin",
        help="Duel weights path used with --check-all",
    )
    ap.add_argument(
        "--solo-weights",
        default="assets/ppo_weights_h48.bin",
        help="Solo H48 weights path used with --check-all",
    )
    ap.add_argument(
        "--patch",
        default="",
        help="Optional path to play.html to update the target Q8 constant in-place",
    )
    ap.add_argument(
        "--print-b64",
        action="store_true",
        help="Print the base64 payload to stdout",
    )
    ap.add_argument(
        "--dump-ref-json",
        action="store_true",
        help="Print deterministic float32/Q8 reference JSON to stdout (for CI JS parity tests)",
    )
    args = ap.parse_args()

    if args.patch and (args.check or args.check_all):
        ap.error("--patch cannot be combined with --check or --check-all")

    if args.check_all:
        duel_res = process_weights(
            args.duel_weights, fmt="ppo2", target="duel", check_path=args.check_all
        )
        solo_res = process_weights(
            args.solo_weights, fmt="legacy", target="solo", check_path=args.check_all
        )
        if args.dump_ref_json:
            print(json.dumps({"duel": duel_res, "solo": solo_res}))
        return

    res = process_weights(
        args.weights,
        fmt=args.format,
        target=args.target,
        check_path=args.check,
        patch_path=args.patch,
    )

    if args.dump_ref_json:
        print(json.dumps(res))
    elif args.print_b64:
        print(res["b64"])


if __name__ == "__main__":
    main()
