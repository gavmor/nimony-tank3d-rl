#!/usr/bin/env python3
"""Automated FLMM (Fuzzy-Logic Maintainability Model) static complexity gate.

Implements the method-level maintainability thresholds from Ozturk (2025),
"Analyzing maintainability factors in open-source game engines: implications
for game developers," Multimedia Tools and Applications 84:43929-43957
(Tables 2 & 5):
  - LOC (`code`): L <= 50, M <= 100, H <= 200, VH > 200
  - Cyclomatic (`vg`): L <= 10, M <= 20, H <= 50, VH > 50
  - Essential (`evg`): L <= 4, M <= 8, H <= 14, VH > 14

Star rating (cumulative % of procedure LOC):
  5*: VH == 0%, H == 0%, M <= 25%
  4*: VH == 0%, H <= 5%, M <= 30%
  3*: VH == 0%, H <= 10%, M <= 40%
  2*: VH <= 5%, H <= 15%, M <= 50%
  1*: otherwise
"""

import argparse
import glob
import os
import re
import sys


def strip_nim_comment(line: str) -> str:
    in_str = False
    esc = False
    out = []
    for c in line:
        if in_str:
            out.append(c)
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
                out.append(c)
            elif c == "#":
                break
            else:
                out.append(c)
    return "".join(out)


def has_body_equals(sig: str) -> bool:
    dp = db = dc = 0
    in_str = False
    k = 0
    while k < len(sig):
        ch = sig[k]
        if in_str:
            if ch == "\\":
                k += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "(":
                dp += 1
            elif ch == ")":
                dp = max(0, dp - 1)
            elif ch == "[":
                db += 1
            elif ch == "]":
                db = max(0, db - 1)
            elif ch == "{":
                dc += 1
            elif ch == "}":
                dc = max(0, dc - 1)
            elif ch == "=" and dp == 0 and db == 0 and dc == 0:
                prev = sig[k - 1] if k > 0 else " "
                nxt = sig[k + 1] if k + 1 < len(sig) else " "
                if prev not in ("=", "!", "<", ">", ":") and nxt != "=":
                    return True
        k += 1
    return False


def analyze_nim_file(path: str, repo_root: str):
    with open(path, "r", encoding="utf-8") as f:
        raw_lines = f.readlines()
    lines = [strip_nim_comment(l.rstrip("\n")) for l in raw_lines]
    decl_re = re.compile(
        r"^(\s*)(proc|func|method|iterator|template)\s+(`[^`]+`|[A-Za-z_][A-Za-z0-9_]*)\*?"
    )
    procs = []
    n = len(lines)
    i = 0
    while i < n:
        m = decl_re.match(lines[i])
        if not m:
            i += 1
            continue
        base_indent = len(m.group(1))
        kind, name = m.group(2), m.group(3)
        start_line = i + 1
        j = i
        combined = lines[i]
        has_body = False
        while True:
            if has_body_equals(combined):
                has_body = True
                break
            if j + 1 >= n:
                break
            nxt = lines[j + 1]
            open_delims = (
                combined.count("(") - combined.count(")") > 0
                or combined.count("[") - combined.count("]") > 0
                or combined.count("{") - combined.count("}") > 0
            )
            if (
                open_delims
                or combined.rstrip().endswith((",", ";", "(", "[", ":"))
                or nxt.strip().startswith("{.")
            ):
                j += 1
                combined += "\n" + nxt
            else:
                break
        if not has_body:
            i = j + 1
            continue

        k = j + 1
        last_code_idx = j
        while k < n:
            if lines[k].strip() == "":
                k += 1
                continue
            indent = len(raw_lines[k]) - len(raw_lines[k].lstrip(" "))
            if indent <= base_indent:
                break
            last_code_idx = k
            k += 1

        body_lines = [lines[idx] for idx in range(i, last_code_idx + 1)]
        loc = sum(1 for l in body_lines if l.strip())
        vg = 1
        evg_breaks = 0
        for idx_l, bl in enumerate(body_lines):
            s = bl.strip()
            if not s:
                continue
            if idx_l <= (j - i):
                ep = bl.rfind("=")
                if ep != -1:
                    s = bl[ep + 1 :].strip()
                else:
                    continue
            s_nostr = re.sub(r'"(?:\\.|[^"\\])*"', '""', s)
            vg += len(re.findall(r"\b(?:if|elif|while|for|except)\b", s_nostr))
            if re.match(r"^of\b", s_nostr):
                vg += 1
            vg += len(re.findall(r"\b(?:and|or)\b", s_nostr))
            if re.search(r"\b(?:break|continue)\b", s_nostr):
                evg_breaks += 1
            if re.search(r"\breturn\b", s_nostr) and idx_l < len(body_lines) - 1:
                evg_breaks += 1
        evg = min(vg, 1 + evg_breaks)
        procs.append(
            {
                "file": os.path.relpath(path, repo_root),
                "kind": kind,
                "name": name,
                "start": start_line,
                "end": last_code_idx + 1,
                "loc": loc,
                "vg": vg,
                "evg": evg,
            }
        )
        i = last_code_idx + 1

    total_loc = sum(1 for l in lines if l.strip())
    return total_loc, procs


def classify(val: int, t1: int, t2: int, t3: int) -> int:
    if val <= t1:
        return 0
    if val <= t2:
        return 1
    if val <= t3:
        return 2
    return 3


def risk_class(proc: dict):
    cl = classify(proc["loc"], 50, 100, 200)
    cv = classify(proc["vg"], 10, 20, 50)
    ce = classify(proc["evg"], 4, 8, 14)
    return max(cl, cv, ce), (cl, cv, ce)


def flmm_stars(pct_m: float, pct_h: float, pct_vh: float) -> int:
    if pct_vh == 0.0 and pct_h == 0.0 and pct_m <= 25.0:
        return 5
    if pct_vh == 0.0 and pct_h <= 5.0 and pct_m <= 30.0:
        return 4
    if pct_vh == 0.0 and pct_h <= 10.0 and pct_m <= 40.0:
        return 3
    if pct_vh <= 5.0 and pct_h <= 15.0 and pct_m <= 50.0:
        return 2
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="FLMM static maintainability gate for Nimony modules")
    parser.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    parser.add_argument("--min-stars", type=int, default=5, help="Minimum required overall FLMM stars (default: 5)")
    parser.add_argument("--max-h-pct", type=float, default=0.0, help="Maximum allowed High-risk proc-LOC %% (default: 0.0)")
    parser.add_argument("--max-vh-pct", type=float, default=0.0, help="Maximum allowed Very-High-risk proc-LOC %% (default: 0.0)")
    args = parser.parse_args()

    repo = os.path.abspath(args.repo)
    candidates = (
        glob.glob(os.path.join(repo, "*.nim"))
        + glob.glob(os.path.join(repo, "src", "**", "*.nim"), recursive=True)
        + glob.glob(os.path.join(repo, "plugins", "*.nim"))
        + [
            p
            for p in (
                os.path.join(repo, "tests", "enet_rollback.nim"),
                os.path.join(repo, "tests", "wan_test.nim"),
            )
            if os.path.isfile(p)
        ]
    )
    nim_files = sorted(set(candidates))
    if not nim_files:
        print(f"FAIL [flmm]: zero .nim files matched under {repo}", file=sys.stderr)
        return 1
    all_procs = []
    tot_file_loc = 0

    print(f"{'File':40s} {'LOC':>5s} {'Procs':>5s} {'MaxLOC':>6s} {'MaxVG':>5s} {'MaxEVG':>6s} {'M%':>5s} {'H%':>5s} {'VH%':>5s} {'FLMM':>4s}")
    for path in nim_files:
        floc, procs = analyze_nim_file(path, repo)
        tot_file_loc += floc
        all_procs.extend(procs)
        ploc = sum(p["loc"] for p in procs)
        b = [0, 0, 0, 0]
        for p in procs:
            rc, _ = risk_class(p)
            b[rc] += p["loc"]
        if ploc > 0:
            pm, ph, pvh = 100.0 * b[1] / ploc, 100.0 * b[2] / ploc, 100.0 * b[3] / ploc
            st = flmm_stars(pm, ph, pvh)
        else:
            pm = ph = pvh = 0.0
            st = 5
        print(
            f"{os.path.relpath(path, repo):40s} {floc:5d} {len(procs):5d} "
            f"{max((p['loc'] for p in procs), default=0):6d} "
            f"{max((p['vg'] for p in procs), default=0):5d} "
            f"{max((p['evg'] for p in procs), default=0):6d} "
            f"{pm:5.1f} {ph:5.1f} {pvh:5.1f} {st:3d}*"
        )

    tot_ploc = sum(p["loc"] for p in all_procs)
    buckets = [0, 0, 0, 0]
    hotspots = []
    for p in all_procs:
        rc, dims = risk_class(p)
        buckets[rc] += p["loc"]
        if rc >= 2:
            hotspots.append((rc, p, dims))

    pl, pm, ph, pvh = [100.0 * x / tot_ploc for x in buckets]
    stars = flmm_stars(pm, ph, pvh)
    print(
        f"\nFLMM SUMMARY ({len(nim_files)} files, {tot_file_loc} LOC, {len(all_procs)} procs): "
        f"L={pl:.1f}% M={pm:.1f}% H={ph:.1f}% VH={pvh:.1f}% => {stars}/5 stars"
    )

    if hotspots:
        rn = ["L", "M", "H", "VH"]
        print("\nHIGH / VERY-HIGH PROCS:")
        for rc, p, (cl, cv, ce) in sorted(hotspots, key=lambda x: (-x[0], -x[1]["loc"])):
            print(
                f"  [{rn[rc]:2s}] {p['file']}:{p['start']}-{p['end']} {p['name']} "
                f"LOC={p['loc']}({rn[cl]}) VG={p['vg']}({rn[cv]}) EVG={p['evg']}({rn[ce]})"
            )

    failed = False
    if pvh > args.max_vh_pct:
        print(f"FAIL [flmm]: VH={pvh:.1f}% exceeds max allowed {args.max_vh_pct:.1f}%", file=sys.stderr)
        failed = True
    if ph > args.max_h_pct:
        print(f"FAIL [flmm]: H={ph:.1f}% exceeds max allowed {args.max_h_pct:.1f}%", file=sys.stderr)
        failed = True
    if stars < args.min_stars:
        print(f"FAIL [flmm]: {stars}/5 stars is below minimum {args.min_stars}/5", file=sys.stderr)
        failed = True
    if failed:
        return 1
    print(f"PASS [flmm]: {stars}/5 stars meets maintainability gate (>= {args.min_stars}/5, H<={args.max_h_pct:.1f}%, VH<={args.max_vh_pct:.1f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
