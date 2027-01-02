# PPO Policy Loader & Non-Finite Weight Validation Test Suite (Issue #93)
# Covers:
#   - IEEE-754 float32 finiteness predicate (`isFiniteWeight`) across finite
#     extremes, subnormals, signed zeros, qNaN, sNaN, +Inf, and -Inf
#   - Valid bundled assets:
#       * `assets/ppo_weights_h48.bin` (legacy headerless Hid=48)
#       * `assets/ppo_weights_h256_duel.bin` (versioned PPO2 Hid=256)
#   - Valid synthetic legacy Hid=256, trailing-critic PPO2, and finite extreme
#     value fixtures
#   - Deterministic non-finite injection (qNaN, sNaN, +Inf, -Inf) into every
#     tensor (aW1, aB1, aW2, aB2, aW3, aB3, logStd, cW1..cB3) of legacy and
#     PPO2 files, verifying fail-closed rejection (`loaded == false`, empty
#     weights, clear diagnostic) and finite fallback outputs from `actGreedy`,
#     `actDuelGreedy`, `decide`, and `decideDuelInput`
#   - Malformed files: missing path, empty file, truncated header/body, wrong
#     size, bad magic, and out-of-range/zero/overflow PPO2 header dimensions
#   - One-time load-time finiteness scan timing benchmark
# Strict non-nil pointers (zero `lenientnils`).

{.passC: "-ffp-contract=off".}

import std / [syncio, math, monotimes]
import game/sim/tank3d_core, game/sim/client_sim, training/ppo_policy

const
  TmpPath = "/tmp/nimony_test_ppo_policy_loader.bin"
  SoloAsset = "assets/ppo_weights_h48.bin"
  DuelAsset = "assets/ppo_weights_h256_duel.bin"

  BitsPosInf = 0x7F800000'u32
  BitsNegInf = 0xFF800000'u32
  BitsPosQNaN = 0x7FC00000'u32
  BitsNegQNaN = 0xFFC00000'u32
  BitsPosSNaN = 0x7F800001'u32
  BitsNegSNaN = 0xFF800001'u32
  BitsFltMax = 0x7F7FFFFF'u32
  BitsNegFltMax = 0xFF7FFFFF'u32
  BitsMinNormal = 0x00800000'u32
  BitsMinSubnormal = 0x00000001'u32
  BitsMaxSubnormal = 0x007FFFFF'u32
  BitsNegZero = 0x80000000'u32

proc cRemove(path: cstring): cint {.importc: "remove", header: "<stdio.h>".}

proc check(cond: bool; msg: string) =
  if not cond:
    echo "FAIL: ", msg
    quit(1)

proc f32FromBits(bits: uint32): float32 {.inline.} =
  var b = bits
  cast[ptr float32](addr b)[]

proc f32ToBits(x: float32): uint32 {.inline.} =
  var v = x
  cast[ptr uint32](addr v)[]

proc removeIfExists(path: string) =
  var p = path
  discard cRemove(toCString(p))

proc containsSub(haystack, needle: string): bool =
  if needle.len == 0: return true
  if needle.len > haystack.len: return false
  for i in 0 .. (haystack.len - needle.len):
    var matched = true
    for j in 0 ..< needle.len:
      if haystack[i + j] != needle[j]:
        matched = false
        break
    if matched: return true
  result = false

proc readAllBytes(path: string): seq[uint8] =
  var f: File = default(File)
  check(open(f, path, fmRead), "failed to open asset: " & path)
  var sz = 0
  try:
    setFilePos(f, 0'i64, fspEnd)
    sz = int(getFilePos(f))
    setFilePos(f, 0'i64, fspSet)
  except:
    f.close()
    check(false, "failed to seek asset: " & path)
  result = newSeq[uint8](sz)
  if sz > 0:
    check(f.readBuffer(addr result[0], sz) == sz, "short read on asset: " & path)
  f.close()

proc writeBytes(path: string; data: openArray[uint8]; count: int = -1) =
  let n = if count < 0: data.len else: count
  var f: File = default(File)
  check(open(f, path, fmWrite), "failed to open temp file for write: " & path)
  if n > 0:
    check(f.writeBuffer(unsafeAddr data[0], n) == n, "short write to temp file")
  flushFile(f)
  check(not failed(f), "flush failed on temp file")
  f.close()

proc patchU32(buf: var seq[uint8]; byteOff: int; val: uint32) =
  buf[byteOff + 0] = uint8(val and 0xFF'u32)
  buf[byteOff + 1] = uint8((val shr 8) and 0xFF'u32)
  buf[byteOff + 2] = uint8((val shr 16) and 0xFF'u32)
  buf[byteOff + 3] = uint8((val shr 24) and 0xFF'u32)

proc makeSampleObs(): array[ObsDim, float32] =
  result = default(array[ObsDim, float32])
  for i in 0 ..< ObsDim:
    result[i] = float32(sin(float64(i + 1) * 0.45)) * 0.5'f32

proc makeSampleDuelObs(): array[DuelObsDim, float32] =
  result = default(array[DuelObsDim, float32])
  for i in 0 ..< DuelObsDim:
    result[i] = float32(cos(float64(i + 1) * 0.37)) * 0.5'f32

proc checkFiniteActions2(a: array[ActDim, float32]; ctx: string) =
  for i in 0 ..< ActDim:
    check(isFiniteWeight(a[i]), ctx & ": action[" & $i & "] is not finite")
    check(a[i] >= -1.0'f32 and a[i] <= 1.0'f32, ctx & ": action[" & $i & "] out of [-1, 1]")

proc checkFiniteActions4(a: array[DuelActDim, float32]; ctx: string) =
  for i in 0 ..< DuelActDim:
    check(isFiniteWeight(a[i]), ctx & ": duel action[" & $i & "] is not finite")
    check(a[i] >= -1.0'f32 and a[i] <= 1.0'f32, ctx & ": duel action[" & $i & "] out of [-1, 1]")

proc checkUnloadedSafety(pol: PpoPolicy; w: ClientWorld; bot: ScriptedBotPolicy;
                         obs: array[ObsDim, float32]; duelObs: array[DuelObsDim, float32];
                         ctx: string) =
  check(not pol.loaded, ctx & ": expected loaded == false")
  check(pol.hid == 0, ctx & ": expected hid == 0")
  check(pol.weights.len == 0, ctx & ": expected empty weights")
  let a2 = actGreedy(pol, obs)
  check(a2[0] == 0.0'f32 and a2[1] == 0.0'f32, ctx & ": unloaded actGreedy must be zero")
  let d2 = decide(pol, obs)
  check(d2[0] == 0.0'f32 and d2[1] == 0.0'f32, ctx & ": unloaded decide must be zero")
  let a4 = actDuelGreedy(pol, duelObs)
  for i in 0 ..< DuelActDim:
    check(a4[i] == 0.0'f32, ctx & ": unloaded actDuelGreedy must be zero")
  let fallbackInp = decideDuelInput(default(PpoPolicy), bot, w, 0)
  let rejectedInp = decideDuelInput(pol, bot, w, 0)
  check(rejectedInp.lCmdQ == fallbackInp.lCmdQ and
        rejectedInp.rCmdQ == fallbackInp.rCmdQ and
        rejectedInp.aimYawQ == fallbackInp.aimYawQ and
        rejectedInp.flags == fallbackInp.flags,
        ctx & ": decideDuelInput must fall back identically to ScriptedBotPolicy")

proc testFinitePredicate() =
  check(isFiniteWeight(0.0'f32), "+0.0 must be finite")
  check(isFiniteWeight(f32FromBits(BitsNegZero)), "-0.0 must be finite")
  check(isFiniteWeight(1.0'f32), "1.0 must be finite")
  check(isFiniteWeight(-12345.625'f32), "-12345.625 must be finite")
  check(isFiniteWeight(f32FromBits(BitsFltMax)), "+FLT_MAX must be finite")
  check(isFiniteWeight(f32FromBits(BitsNegFltMax)), "-FLT_MAX must be finite")
  check(isFiniteWeight(f32FromBits(BitsMinNormal)), "min normal must be finite")
  check(isFiniteWeight(f32FromBits(BitsMinSubnormal)), "min subnormal must be finite")
  check(isFiniteWeight(f32FromBits(BitsMaxSubnormal)), "max subnormal must be finite")
  check(isFiniteWeight(f32FromBits(0x80000001'u32)), "neg min subnormal must be finite")

  check(not isFiniteWeight(f32FromBits(BitsPosInf)), "+Inf must be non-finite")
  check(not isFiniteWeight(f32FromBits(BitsNegInf)), "-Inf must be non-finite")
  check(not isFiniteWeight(f32FromBits(BitsPosQNaN)), "+qNaN must be non-finite")
  check(not isFiniteWeight(f32FromBits(BitsNegQNaN)), "-qNaN must be non-finite")
  check(not isFiniteWeight(f32FromBits(BitsPosSNaN)), "+sNaN must be non-finite")
  check(not isFiniteWeight(f32FromBits(BitsNegSNaN)), "-sNaN must be non-finite")
  check(not isFiniteWeight(f32FromBits(0x7FFFFFFF'u32)), "0x7FFFFFFF NaN must be non-finite")
  check(not isFiniteWeight(f32FromBits(0xFFFFFFFF'u32)), "0xFFFFFFFF NaN must be non-finite")
  echo "PASS [1/7]: IEEE-754 float32 finiteness predicate"

proc testValidBundledAssets(w: ClientWorld; bot: ScriptedBotPolicy;
                            obs: array[ObsDim, float32]; duelObs: array[DuelObsDim, float32]) =
  var errSolo = ""
  let solo = loadPpoPolicy(SoloAsset, errSolo)
  let solo1 = loadPpoPolicy(SoloAsset)
  check(solo.loaded and solo1.loaded, "bundled Hid=48 asset must load")
  check(errSolo.len == 0, "valid Hid=48 asset must have empty errMsg, got: " & errSolo)
  check(solo.hid == 48 and solo.obsDim == ObsDim and solo.actDim == ActDim and not solo.isDuel,
        "unexpected Hid=48 metadata")
  check(solo.weights.len == expectedParamCount(48), "unexpected Hid=48 weight count")
  check(solo.weights.len == solo1.weights.len, "1-arg and 2-arg solo weight count mismatch")
  let aSolo = actGreedy(solo, obs)
  let aSolo1 = actPolicy(solo1, obs)
  checkFiniteActions2(aSolo, "bundled Hid=48")
  check(f32ToBits(aSolo[0]) == f32ToBits(aSolo1[0]) and f32ToBits(aSolo[1]) == f32ToBits(aSolo1[1]),
        "1-arg and 2-arg solo actions must be bitwise identical")
  discard decideDuelInput(solo, bot, w, 0)

  var errDuel = ""
  let duel = loadPpoPolicy(DuelAsset, errDuel)
  let duel1 = loadPpoPolicy(DuelAsset)
  check(duel.loaded and duel1.loaded, "bundled PPO2 Hid=256 asset must load")
  check(errDuel.len == 0, "valid PPO2 asset must have empty errMsg, got: " & errDuel)
  check(duel.hid == 256 and duel.obsDim == DuelObsDim and duel.actDim == DuelActDim and duel.isDuel,
        "unexpected PPO2 metadata")
  check(duel.weights.len == expectedDuelActorParams(DuelObsDim, DuelActDim, 256),
        "unexpected PPO2 weight count")
  let aDuel = actDuelGreedy(duel, duelObs)
  let aDuel1 = actDuelGreedy(duel1, duelObs)
  checkFiniteActions4(aDuel, "bundled PPO2")
  for i in 0 ..< DuelActDim:
    check(f32ToBits(aDuel[i]) == f32ToBits(aDuel1[i]), "1-arg and 2-arg PPO2 actions must match")
  checkFiniteActions2(actGreedy(duel, obs), "bundled PPO2 via actGreedy")
  discard decideDuelInput(duel, bot, w, 0)
  echo "PASS [2/7]: Valid bundled assets (Hid=48 legacy & Hid=256 PPO2)"

proc testValidSyntheticAndFiniteExtremes(obs: array[ObsDim, float32];
                                         duelObs: array[DuelObsDim, float32]) =
  # Legacy Hid=256 finite fixture
  let h256Floats = expectedParamCount(256)
  var raw256 = newSeq[uint8](h256Floats * sizeof(float32))
  patchU32(raw256, 0, f32ToBits(0.01'f32))
  patchU32(raw256, (h256Floats - 1) * 4, f32ToBits(-0.02'f32))
  writeBytes(TmpPath, raw256)
  var err = ""
  let pol256 = loadPpoPolicy(TmpPath, err)
  check(pol256.loaded and err.len == 0, "valid legacy Hid=256 fixture must load: " & err)
  check(pol256.hid == 256 and pol256.obsDim == ObsDim and pol256.actDim == ActDim and not pol256.isDuel,
        "legacy Hid=256 metadata mismatch")
  checkFiniteActions2(actGreedy(pol256, obs), "legacy Hid=256")

  # Legacy Hid=48 with finite extreme values (FLT_MAX, -FLT_MAX, subnormals, -0.0)
  var raw48 = readAllBytes(SoloAsset)
  patchU32(raw48, 0, BitsFltMax)
  patchU32(raw48, 4, BitsNegFltMax)
  patchU32(raw48, 8, BitsMinSubnormal)
  patchU32(raw48, 12, BitsNegZero)
  writeBytes(TmpPath, raw48)
  let pol48Ext = loadPpoPolicy(TmpPath, err)
  check(pol48Ext.loaded and err.len == 0, "finite extremes in legacy Hid=48 must load: " & err)
  check(pol48Ext.hid == 48 and pol48Ext.obsDim == ObsDim and pol48Ext.actDim == ActDim,
        "finite extreme legacy Hid=48 metadata mismatch")

  # PPO2 with finite extreme values + extra trailing critic bytes
  var rawDuel = readAllBytes(DuelAsset)
  patchU32(rawDuel, sizeof(Ppo2Header) + 0, BitsFltMax)
  patchU32(rawDuel, sizeof(Ppo2Header) + 4, BitsNegFltMax)
  patchU32(rawDuel, sizeof(Ppo2Header) + 8, BitsMinSubnormal)
  patchU32(rawDuel, sizeof(Ppo2Header) + 12, BitsNegZero)
  for k in 0 ..< 64:
    rawDuel.add(0'u8)
  writeBytes(TmpPath, rawDuel)
  let polDuelExt = loadPpoPolicy(TmpPath, err)
  check(polDuelExt.loaded and err.len == 0, "finite extremes + trailing bytes in PPO2 must load: " & err)
  check(polDuelExt.hid == 256 and polDuelExt.obsDim == DuelObsDim and polDuelExt.actDim == DuelActDim,
        "finite extreme PPO2 metadata mismatch")
  check(polDuelExt.weights.len == expectedDuelActorParams(DuelObsDim, DuelActDim, 256),
        "PPO2 trailing bytes must not alter actor weight length")
  discard duelObs
  echo "PASS [3/7]: Valid legacy Hid=256, finite extremes, and trailing-bytes PPO2"

proc testCorruptedLegacyTensors(w: ClientWorld; bot: ScriptedBotPolicy;
                                obs: array[ObsDim, float32]; duelObs: array[DuelObsDim, float32]) =
  let base48 = readAllBytes(SoloAsset)
  const
    H = 48
    OffAW1 = 0
    OffAB1 = H * ObsDim                      # 1008
    OffAW2 = OffAB1 + H                      # 1056
    OffAB2 = OffAW2 + H * H                  # 3360
    OffAW3 = OffAB2 + H                      # 3408
    OffAB3 = OffAW3 + ActDim * H             # 3504
    OffLogStd = OffAB3 + ActDim              # 3506
    OffCW1 = OffLogStd + ActDim              # 3508
    OffCB1 = OffCW1 + H * ObsDim             # 4516
    OffCW2 = OffCB1 + H                      # 4564
    OffCB2 = OffCW2 + H * H                  # 6868
    OffCW3 = OffCB2 + H                      # 6916
    OffCB3 = OffCW3 + H                      # 6964 (final float)
  let indices = [
    OffAW1, OffAB1 - 1, OffAB1, OffAW2, OffAB2, OffAW3, OffAB3,
    OffLogStd, OffLogStd + 1, OffCW1, OffCB1, OffCW2, OffCB2, OffCW3, OffCB3
  ]
  let badBits = [BitsPosQNaN, BitsNegSNaN, BitsPosInf, BitsNegInf]
  let badKinds = ["NaN", "NaN", "+Inf", "-Inf"]

  var checkedCount = 0
  for idx in indices:
    for bi in 0 ..< badBits.len:
      var buf = base48
      patchU32(buf, idx * 4, badBits[bi])
      writeBytes(TmpPath, buf)
      var err = ""
      let pol = loadPpoPolicy(TmpPath, err)
      let ctx = "legacy48 idx=" & $idx & " kind=" & badKinds[bi]
      checkUnloadedSafety(pol, w, bot, obs, duelObs, ctx)
      check(containsSub(err, "non-finite weight at index " & $idx),
            ctx & ": errMsg missing index: " & err)
      check(containsSub(err, "(" & badKinds[bi] & ")"),
            ctx & ": errMsg missing kind: " & err)
      checkedCount += 1

  # Also test legacy Hid=256 non-finite rejection across actor, logStd, and final critic bias
  let h256Floats = expectedParamCount(256)
  let h256LogStd = 256 * ObsDim + 256 + 256 * 256 + 256 + ActDim * 256 + ActDim
  let h256Indices = [0, h256LogStd, h256Floats - 1]
  for idx in h256Indices:
    for bi in 0 ..< badBits.len:
      var buf = newSeq[uint8](h256Floats * 4)
      patchU32(buf, idx * 4, badBits[bi])
      writeBytes(TmpPath, buf)
      var err = ""
      let pol = loadPpoPolicy(TmpPath, err)
      let ctx = "legacy256 idx=" & $idx & " kind=" & badKinds[bi]
      checkUnloadedSafety(pol, w, bot, obs, duelObs, ctx)
      check(containsSub(err, "non-finite weight at index " & $idx),
            ctx & ": errMsg missing index: " & err)
      checkedCount += 1

  echo "PASS [4/7]: Corrupted legacy Hid=48 & Hid=256 tensors rejected (", checkedCount, " cases)"

proc testCorruptedPpo2Tensors(w: ClientWorld; bot: ScriptedBotPolicy;
                              obs: array[ObsDim, float32]; duelObs: array[DuelObsDim, float32]) =
  let baseDuel = readAllBytes(DuelAsset)
  const
    H = 256
    O = DuelObsDim
    A = DuelActDim
    OffAW1 = 0
    OffAB1 = H * O                           # 7168
    OffAW2 = OffAB1 + H                      # 7424
    OffAB2 = OffAW2 + H * H                  # 72960
    OffAW3 = OffAB2 + H                      # 73216
    OffAB3 = OffAW3 + A * H                  # 74240
    LastIdx = OffAB3 + A - 1                 # 74243
  let indices = [
    OffAW1, OffAB1 - 1, OffAB1, OffAW2, OffAB2, OffAW3, OffAB3, LastIdx
  ]
  let badBits = [BitsPosQNaN, BitsPosSNaN, BitsPosInf, BitsNegInf]
  let badKinds = ["NaN", "NaN", "+Inf", "-Inf"]

  var checkedCount = 0
  for idx in indices:
    for bi in 0 ..< badBits.len:
      var buf = baseDuel
      patchU32(buf, sizeof(Ppo2Header) + idx * 4, badBits[bi])
      writeBytes(TmpPath, buf)
      var err = ""
      let pol = loadPpoPolicy(TmpPath, err)
      let ctx = "ppo2 idx=" & $idx & " kind=" & badKinds[bi]
      checkUnloadedSafety(pol, w, bot, obs, duelObs, ctx)
      check(containsSub(err, "non-finite weight at index " & $idx),
            ctx & ": errMsg missing index: " & err)
      check(containsSub(err, "(" & badKinds[bi] & ")"),
            ctx & ": errMsg missing kind: " & err)
      checkedCount += 1

  # Confirm 1-arg loadPpoPolicy also fails closed on non-finite PPO2
  var oneArgBuf = baseDuel
  patchU32(oneArgBuf, sizeof(Ppo2Header) + OffAB3 * 4, BitsPosQNaN)
  writeBytes(TmpPath, oneArgBuf)
  let pol1 = loadPpoPolicy(TmpPath)
  checkUnloadedSafety(pol1, w, bot, obs, duelObs, "ppo2 1-arg NaN")

  echo "PASS [5/7]: Corrupted PPO2 Hid=256 tensors rejected (", checkedCount, " cases)"

proc testMalformedFiles(w: ClientWorld; bot: ScriptedBotPolicy;
                        obs: array[ObsDim, float32]; duelObs: array[DuelObsDim, float32]) =
  var err = ""

  # Missing file
  removeIfExists(TmpPath)
  let missing = loadPpoPolicy(TmpPath, err)
  checkUnloadedSafety(missing, w, bot, obs, duelObs, "missing file")
  check(containsSub(err, "failed to open"), "missing file errMsg: " & err)

  # Empty file
  var empty: seq[uint8] = @[]
  writeBytes(TmpPath, empty)
  let pEmpty = loadPpoPolicy(TmpPath, err)
  checkUnloadedSafety(pEmpty, w, bot, obs, duelObs, "empty file")
  check(containsSub(err, "unrecognized"), "empty file errMsg: " & err)

  # Truncated header (15 bytes)
  var baseDuel = readAllBytes(DuelAsset)
  writeBytes(TmpPath, baseDuel, 15)
  let pShortHdr = loadPpoPolicy(TmpPath, err)
  checkUnloadedSafety(pShortHdr, w, bot, obs, duelObs, "truncated header")

  # Header-only PPO2 (16 bytes, 0 body bytes)
  writeBytes(TmpPath, baseDuel, sizeof(Ppo2Header))
  let pHdrOnly = loadPpoPolicy(TmpPath, err)
  checkUnloadedSafety(pHdrOnly, w, bot, obs, duelObs, "header-only PPO2")
  check(containsSub(err, "truncated PPO2"), "header-only PPO2 errMsg: " & err)

  # PPO2 truncated by 1 byte
  writeBytes(TmpPath, baseDuel, baseDuel.len - 1)
  let pTrunc1 = loadPpoPolicy(TmpPath, err)
  checkUnloadedSafety(pTrunc1, w, bot, obs, duelObs, "PPO2 -1B")
  check(containsSub(err, "truncated PPO2"), "PPO2 -1B errMsg: " & err)

  # Legacy Hid=48 truncated by 1 byte and +4 bytes
  let baseSolo = readAllBytes(SoloAsset)
  writeBytes(TmpPath, baseSolo, baseSolo.len - 1)
  let pSoloShort = loadPpoPolicy(TmpPath, err)
  checkUnloadedSafety(pSoloShort, w, bot, obs, duelObs, "legacy48 -1B")
  var soloPlus = baseSolo
  for k in 0 ..< 4: soloPlus.add(0'u8)
  writeBytes(TmpPath, soloPlus)
  let pSoloLong = loadPpoPolicy(TmpPath, err)
  checkUnloadedSafety(pSoloLong, w, bot, obs, duelObs, "legacy48 +4B")

  # Bad magic on PPO2-sized file ("PPO1", "BAD!", 0x00000000)
  for badMagic in [0x50504F31'u32, 0x21444142'u32, 0x00000000'u32]:
    var bm = baseDuel
    patchU32(bm, 0, badMagic)
    writeBytes(TmpPath, bm)
    let pBad = loadPpoPolicy(TmpPath, err)
    checkUnloadedSafety(pBad, w, bot, obs, duelObs, "bad magic")
    check(containsSub(err, "unrecognized"), "bad magic errMsg: " & err)

  # Wrong PPO2 dimensions (0, above max, and 0xFFFFFFFF overflow-like values)
  let badDims = [
    (0'u32, uint32(DuelActDim), 256'u32),
    (uint32(DuelObsDim + 1), uint32(DuelActDim), 256'u32),
    (uint32(DuelObsDim), 0'u32, 256'u32),
    (uint32(DuelObsDim), uint32(DuelActDim + 1), 256'u32),
    (uint32(DuelObsDim), uint32(DuelActDim), 0'u32),
    (uint32(DuelObsDim), uint32(DuelActDim), 257'u32),
    (0xFFFFFFFF'u32, 4'u32, 256'u32),
    (28'u32, 4'u32, 0xFFFFFFFF'u32),
  ]
  for d in badDims:
    var bd = baseDuel
    patchU32(bd, 4, d[0])
    patchU32(bd, 8, d[1])
    patchU32(bd, 12, d[2])
    writeBytes(TmpPath, bd)
    let pDim = loadPpoPolicy(TmpPath, err)
    checkUnloadedSafety(pDim, w, bot, obs, duelObs, "bad PPO2 dims")
    check(containsSub(err, "invalid PPO2 header dimensions"), "bad dims errMsg: " & err)

  echo "PASS [6/7]: Malformed files (missing, empty, truncated, bad magic, bad dims)"

proc benchmarkFinitenessScan() =
  var err = ""
  let solo = loadPpoPolicy(SoloAsset, err)
  let duel = loadPpoPolicy(DuelAsset, err)
  const Iters = 1000
  let t0 = getMonoTime().ticks
  for i in 0 ..< Iters:
    check(validateFiniteWeights(solo.weights, err), "solo scan failed")
  let t1 = getMonoTime().ticks
  for i in 0 ..< Iters:
    check(validateFiniteWeights(duel.weights, err), "duel scan failed")
  let t2 = getMonoTime().ticks
  let soloUs = float64(t1 - t0) / (float64(Iters) * 1000.0)
  let duelUs = float64(t2 - t1) / (float64(Iters) * 1000.0)
  echo "PASS [7/7]: One-time finiteness scan cost: Hid=48 (", solo.weights.len,
       " floats) = ", soloUs, " us/load; PPO2 Hid=256 (", duel.weights.len,
       " floats) = ", duelUs, " us/load"

proc main() =
  var w = default(ClientWorld)
  initClientWorld(w, 0'i32)
  let bot = initScriptedBot()
  let obs = makeSampleObs()
  let duelObs = makeSampleDuelObs()
  testFinitePredicate()
  testValidBundledAssets(w, bot, obs, duelObs)
  testValidSyntheticAndFiniteExtremes(obs, duelObs)
  testCorruptedLegacyTensors(w, bot, obs, duelObs)
  testCorruptedPpo2Tensors(w, bot, obs, duelObs)
  testMalformedFiles(w, bot, obs, duelObs)
  benchmarkFinitenessScan()
  removeIfExists(TmpPath)
  echo "ALL PPO POLICY LOADER TESTS PASSED (#93)"

main()
