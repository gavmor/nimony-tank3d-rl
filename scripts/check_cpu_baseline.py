#!/usr/bin/env python3
"""Inspect x86_64 ELF/PE binaries via objdump and enforce an x86-64 microarchitecture baseline.

Classifies disassembled instructions into x86-64 psABI levels:
  - x86-64-v1: baseline x86-64 (SSE, SSE2)
  - x86-64-v2: CMPXCHG16B, POPCNT, SSE3, SSSE3, SSE4.1, SSE4.2
  - x86-64-v3: AVX, AVX2, BMI1, BMI2, F16C, FMA, LZCNT, MOVBE
  - x86-64-v4: AVX-512 (ZMM/XMM16-31/YMM16-31, opmask %k0-%k7, EVEX decorators)

Guards against silently raising the released binary CPU baseline (e.g., to
x86-64-v4 / AVX-512) and optionally guards the -ffp-contract=off determinism
contract via --forbid-fma.

Pure Python stdlib; includes --self-test.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import os
import re
import subprocess
import sys
from typing import Iterable


LEVEL_ORDER = {
    "x86-64-v1": 1,
    "x86-64-v2": 2,
    "x86-64-v3": 3,
    "x86-64-v4": 4,
}

# x86-64-v2 mnemonics (SSE3, SSSE3, SSE4.1, SSE4.2, POPCNT, CMPXCHG16B)
V2_EXACT = {
    "cmpxchg16b",
    "popcnt",
    # SSE3
    "addsubpd", "addsubps", "fisttp", "fisttpl", "fisttpll", "fisttps",
    "haddpd", "haddps", "hsubpd", "hsubps", "lddqu", "movddup",
    "movshdup", "movsldup",
    # SSSE3
    "pabsb", "pabsd", "pabsw", "palignr", "phaddd", "phaddsw", "phaddw",
    "phsubd", "phsubsw", "phsubw", "pmaddubsw", "pmulhrsw", "pshufb",
    "psignb", "psignd", "psignw",
    # SSE4.1
    "blendpd", "blendps", "blendvpd", "blendvps", "dppd", "dpps",
    "extractps", "insertps", "movntdqa", "mpsadbw", "packusdw",
    "pblendvb", "pblendw", "pcmpeqq", "pextrb", "pextrd", "pextrq",
    "pextrw", "phminposuw", "pinsrb", "pinsrd", "pinsrq", "pmaxsb",
    "pmaxsd", "pmaxud", "pmaxuw", "pminsb", "pminsd", "pminud",
    "pminuw", "pmovsxbd", "pmovsxbq", "pmovsxbw", "pmovsxdq",
    "pmovsxwd", "pmovsxwq", "pmovzxbd", "pmovzxbq", "pmovzxbw",
    "pmovzxdq", "pmovzxwd", "pmovzxwq", "pmuldq", "pmulld", "ptest",
    "roundpd", "roundps", "roundsd", "roundss",
    # SSE4.2
    "crc32", "crc32b", "crc32l", "crc32q", "crc32w",
    "pcmpestri", "pcmpestrm", "pcmpgtq", "pcmpistri", "pcmpistrm",
}

# x86-64-v3 non-VEX mnemonics (BMI1, BMI2, LZCNT, MOVBE)
V3_BMI_EXACT = {
    # BMI1
    "andn", "bextr", "blsi", "blsmsk", "blsr", "tzcnt",
    # BMI2
    "bzhi", "mulx", "pdep", "pext", "rorx", "sarx", "shlx", "shrx",
    # LZCNT / MOVBE
    "lzcnt", "movbe",
}

# FMA3 mnemonics (subset of x86-64-v3, forbidden when -ffp-contract=off is enforced)
FMA_RE = re.compile(r"^vf(n)?m(add|sub|addsub|subadd)(132|213|231)(ps|pd|ss|sd)$")

# x86-64-v4 / AVX-512 indicators
V4_OPMASK_MNEMONIC_RE = re.compile(
    r"^k(mov|and|andn|or|xor|xnor|not|add|shiftl|shiftr|test|ortest|unpck)[bdqw]$"
)
V4_MNEMONIC_PREFIXES = (
    "vpternlog", "vcompress", "vexpand", "vpermt2", "vpermi2",
    "vscatter", "vpconflict", "vplzcnt", "vpopcnt", "vdbpsadbw",
    "vpmultishiftqb", "valign", "vblendm", "vpblendm", "vfixupimm",
    "vfpclass", "vgetexp", "vgetmant", "vrange", "vreduce",
    "vrndscale", "vscalef", "vrcp14", "vrsqrt14",
)
V4_OPERAND_RE = re.compile(
    r"(%zmm\d+\b|%(?:x|y)mm(?:1[6-9]|2\d|3[01])\b|\{%k[0-7]\}|%k[0-7]\b|"
    r"\{(?:rn|rd|ru|rz)-sae\}|\{sae\}|\{1to(?:2|4|8|16)\})"
)
YMM_RE = re.compile(r"%ymm\d+\b")

# Match an objdump --no-show-raw-insn disassembly line:
#   "  1234:	vmovss 0x10(%rsp),%xmm0"
INSN_LINE_RE = re.compile(r"^\s*[0-9a-fA-F]+:\s+(?:(?:lock|rep|repz|repnz|data16|addr32|rex(?:\.[a-zA-Z]+)?)\s+)*([a-z][a-z0-9]*)\b(.*)$")


@dataclass
class IsaReport:
    path: str
    detected_level: str
    total_insns: int
    v2_count: int
    avx_count: int
    ymm_count: int
    bmi_count: int
    fma_count: int
    v4_count: int
    v2_samples: list[str]
    avx_samples: list[str]
    bmi_samples: list[str]
    fma_samples: list[str]
    v4_samples: list[str]


NON_AVX_V_EXACT = {
    "verr", "verw", "vmcall", "vmclear", "vmfunc", "vmgexit", "vmlaunch",
    "vmload", "vmmcall", "vmptrld", "vmptrst", "vmread", "vmresume", "vmrun",
    "vmsave", "vmwrite", "vmxoff", "vmxon",
}


def analyze_disassembly(lines: Iterable[str], path: str = "<stdin>") -> IsaReport:
    total = 0
    v2_ops: Counter[str] = Counter()
    avx_ops: Counter[str] = Counter()
    bmi_ops: Counter[str] = Counter()
    fma_ops: Counter[str] = Counter()
    v4_ops: Counter[str] = Counter()
    ymm_count = 0

    for line in lines:
        m = INSN_LINE_RE.match(line)
        if not m:
            continue
        mnemonic = m.group(1)
        operands = m.group(2)
        total += 1

        # Strip optional AT&T operand size suffix for BMI/LZCNT/MOVBE checks (e.g. andnl, shlxq)
        base_mnem = mnemonic
        if base_mnem not in V3_BMI_EXACT and base_mnem not in V2_EXACT and len(base_mnem) > 3 and base_mnem[-1] in ("l", "q", "w"):
            cand = base_mnem[:-1]
            if cand in V3_BMI_EXACT or cand in V2_EXACT:
                base_mnem = cand

        # Check x86-64-v4 (AVX-512) first
        if (
            V4_OPMASK_MNEMONIC_RE.match(mnemonic)
            or mnemonic.startswith(V4_MNEMONIC_PREFIXES)
            or V4_OPERAND_RE.search(operands)
        ):
            v4_ops[mnemonic] += 1
            continue

        # Check FMA3 (subset of v3)
        if FMA_RE.match(mnemonic):
            fma_ops[mnemonic] += 1
            avx_ops[mnemonic] += 1
            if YMM_RE.search(operands):
                ymm_count += 1
            continue

        # Check VEX-encoded AVX/AVX2/F16C instructions (exclude VMX/SVM/segment ops)
        if mnemonic.startswith("v") and mnemonic not in NON_AVX_V_EXACT:
            avx_ops[mnemonic] += 1
            if YMM_RE.search(operands):
                ymm_count += 1
            continue

        # Check BMI1/BMI2/LZCNT/MOVBE (x86-64-v3)
        if base_mnem in V3_BMI_EXACT:
            bmi_ops[base_mnem] += 1
            continue

        # Check x86-64-v2
        if base_mnem in V2_EXACT:
            v2_ops[base_mnem] += 1
            continue

    v2_count = sum(v2_ops.values())
    avx_count = sum(avx_ops.values())
    bmi_count = sum(bmi_ops.values())
    fma_count = sum(fma_ops.values())
    v4_count = sum(v4_ops.values())

    if v4_count > 0:
        level = "x86-64-v4"
    elif avx_count > 0 or bmi_count > 0 or fma_count > 0:
        level = "x86-64-v3"
    elif v2_count > 0:
        level = "x86-64-v2"
    else:
        level = "x86-64-v1"

    return IsaReport(
        path=path,
        detected_level=level,
        total_insns=total,
        v2_count=v2_count,
        avx_count=avx_count,
        ymm_count=ymm_count,
        bmi_count=bmi_count,
        fma_count=fma_count,
        v4_count=v4_count,
        v2_samples=[k for k, _ in v2_ops.most_common(5)],
        avx_samples=[k for k, _ in avx_ops.most_common(5)],
        bmi_samples=[k for k, _ in bmi_ops.most_common(5)],
        fma_samples=[k for k, _ in fma_ops.most_common(5)],
        v4_samples=[k for k, _ in v4_ops.most_common(5)],
    )


def inspect_binary(path: str, objdump_bin: str = "objdump") -> IsaReport:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"binary not found: {path}")
    proc = subprocess.Popen(
        [objdump_bin, "-d", "--no-show-raw-insn", path],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    )
    assert proc.stdout is not None and proc.stderr is not None
    report = analyze_disassembly(proc.stdout, path=path)
    stderr_out = proc.stderr.read()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{objdump_bin} failed on {path} (exit {rc}): {stderr_out.strip()}")
    if report.total_insns == 0:
        raise RuntimeError(f"{objdump_bin} produced 0 disassembled instructions for {path}")
    return report


def run_self_test() -> int:
    sample_v1 = [
        "  1000:\tmov    %rdi,%rax",
        "  1003:\taddss  %xmm1,%xmm0",
        "  1007:\tret",
    ]
    r1 = analyze_disassembly(sample_v1, "v1")
    assert r1.detected_level == "x86-64-v1", r1

    sample_v2 = sample_v1 + [
        "  1010:\tpopcnt %rax,%rcx",
        "  1015:\tpshufb %xmm1,%xmm0",
    ]
    r2 = analyze_disassembly(sample_v2, "v2")
    assert r2.detected_level == "x86-64-v2" and r2.v2_count == 2, r2

    sample_v3 = sample_v2 + [
        "  1020:\tvmovdqu (%rdi),%ymm0",
        "  1024:\tshlx   %rcx,%rdx,%rax",
        "  1029:\tandn   %rax,%rbx,%rcx",
    ]
    r3 = analyze_disassembly(sample_v3, "v3")
    assert r3.detected_level == "x86-64-v3" and r3.avx_count == 1 and r3.ymm_count == 1 and r3.bmi_count == 2 and r3.fma_count == 0, r3

    sample_fma = sample_v3 + [
        "  1030:\tvfmadd213ss %xmm2,%xmm1,%xmm0",
    ]
    rfma = analyze_disassembly(sample_fma, "v3_fma")
    assert rfma.detected_level == "x86-64-v3" and rfma.fma_count == 1, rfma

    sample_v4 = sample_v3 + [
        "  1040:\tvaddps %zmm1,%zmm0,%zmm0{%k1}",
        "  1046:\tkmovw  %eax,%k1",
    ]
    r4 = analyze_disassembly(sample_v4, "v4")
    assert r4.detected_level == "x86-64-v4" and r4.v4_count == 2, r4

    print("check_cpu_baseline.py --self-test PASSED (v1, v2, v3, v3+FMA, v4/AVX-512 verified)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify x86_64 ISA baseline of compiled binaries via objdump disassembly."
    )
    parser.add_argument("binaries", nargs="*", help="Paths to x86_64 ELF or PE binaries")
    parser.add_argument(
        "--max-level",
        choices=list(LEVEL_ORDER.keys()),
        default="x86-64-v3",
        help="Maximum allowed x86-64 ISA level (default: x86-64-v3)",
    )
    parser.add_argument(
        "--min-level",
        choices=list(LEVEL_ORDER.keys()),
        default=None,
        help="Optional minimum expected x86-64 ISA level",
    )
    parser.add_argument(
        "--forbid-fma",
        action="store_true",
        help="Fail if any FMA3 instructions are present (guards -ffp-contract=off determinism)",
    )
    parser.add_argument(
        "--objdump",
        default="objdump",
        help="Path to objdump executable (default: objdump)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in unit tests on synthetic disassembly snippets",
    )

    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if not args.binaries:
        parser.error("at least one binary path is required unless --self-test is given")

    max_ord = LEVEL_ORDER[args.max_level]
    min_ord = LEVEL_ORDER[args.min_level] if args.min_level else None
    failures = 0

    for bin_path in args.binaries:
        try:
            rep = inspect_binary(bin_path, objdump_bin=args.objdump)
        except Exception as exc:
            print(f"ERROR: {bin_path}: {exc}", file=sys.stderr)
            failures += 1
            continue

        det_ord = LEVEL_ORDER[rep.detected_level]
        status = "OK"
        reasons = []
        if det_ord > max_ord:
            reasons.append(
                f"detected {rep.detected_level} exceeds max allowed {args.max_level} "
                f"(v4 ops={rep.v4_count}: {rep.v4_samples})"
            )
        if min_ord is not None and det_ord < min_ord:
            reasons.append(
                f"detected {rep.detected_level} is below expected min {args.min_level}"
            )
        if args.forbid_fma and rep.fma_count > 0:
            reasons.append(
                f"found {rep.fma_count} FMA instructions ({rep.fma_samples}) violating -ffp-contract=off"
            )

        if reasons:
            status = "FAIL"
            failures += 1

        summary = (
            f"CPU-ISA {status}: {os.path.basename(rep.path)} -> {rep.detected_level} "
            f"(insns={rep.total_insns}, v2={rep.v2_count}, avx={rep.avx_count}, "
            f"ymm={rep.ymm_count}, bmi={rep.bmi_count} {rep.bmi_samples}, "
            f"fma={rep.fma_count}, avx512={rep.v4_count})"
        )
        if reasons:
            print(f"{summary} | {'; '.join(reasons)}", file=sys.stderr)
        else:
            print(summary)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
