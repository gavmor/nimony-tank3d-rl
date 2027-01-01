# ab_harness.nim — Host-side Phase 4 blind A/B harness (client + -d:hud)
# Pre-bakes 3-lap ghost-rutted ClientWorld snapshots (~49.3 KB POD each) and
# provides ~1.2 us memcpy slot swaps, catch-trial minimum spacing, damped
# Newton-Raphson MAP Bradley-Terry ranking with Laplace 95% CI, incremental
# JSON vote persistence, and a blind Dear ImGui HUD.

{.passC: "-ffp-contract=off".}

import std / [json, math, random, syncio]
import tank3d_core, client_sim, terrain_config, ppo_policy
when defined(hud):
  import cimgui

const
  BakeLaps*       = 3
  BakeMaxTicks*   = 2700       # 90s safety cap at 30 Hz
  CatchTrials*    = 3          # Silent repeated pairs (slots flipped) for consistency
  SlotCapSecs*    = 15.0'f32
  AbCenterZ*      = float32(GridD) * 0.5'f32
  AbStartX*       = 10.0'f32
  AbStartZ*       = AbCenterZ
  AbWpRadius      = 3.5'f32
  AbMaxTrackVel   = 14.5'f32

  BtRidgeLambda   = 0.1'f64
  BtMaxIters      = 25
  BtTol           = 1e-8'f64
  EloScale        = 173.71779276130073'f64  # 400.0 / ln(10.0)

  AbLoopX: array[4, float32] = [10.0'f32, 54.0'f32, 50.0'f32, 14.0'f32]
  AbLoopZ: array[4, float32] = [AbCenterZ, AbCenterZ, AbCenterZ + 14.0'f32, AbCenterZ + 14.0'f32]

type
  AbGhostDriver* = concept
    proc actGhost(d: Self; w: ClientWorld; wpIdx: int): array[2, float32]

  AbNaiveGhost* = object
    vel*, steerGain*: float32

  AbPpoGhost* = object
    policy*: ptr PolicyWeights

  AbPair* = object
    slotA*, slotB*: int32      # Indices into configs / snapshots
    isCatch*: bool

  AbVote* = object
    trialIdx*: int32
    winnerCfg*, loserCfg*: int32
    pickedSlot*: string        # "A" or "B" (slot/recency bias audit)
    loserTag*: string          # "", "sinks", "snags", "stiff"
    secsA*, secsB*: float32
    isCatch*: bool

  BtEntry* = object
    cfgIdx*: int32
    wins*, losses*: int32
    theta*: float32
    elo*: float32

  AbSummary* = object
    ranked*: seq[BtEntry]
    topWinProb*: float32
    topWinCiLo*, topWinCiHi*: float32
    topConfidence*: float32
    catchAgreePct*: float32

  BtFit = object
    theta: seq[float64]
    cholH: seq[float64]

  VoteTally = object
    winMat: seq[int32]
    wins: seq[int32]
    losses: seq[int32]

  TopGapStats = object
    winProb, ciLo, ciHi, confidence: float32

  AbSession* = object
    active*: bool
    configs*: seq[TerrainConfig]
    snapshots*: seq[ClientWorld]
    pairs*: seq[AbPair]
    votes*: seq[AbVote]
    cursor*: int
    activeSlot*: int           # 0 = A, 1 = B
    seenMask*: uint8           # bit 0 = drove A, bit 1 = drove B
    slotSecs*: array[2, float32]
    loserTag*: string
    outPath*: string

# --- Ghost Bakers (Static Dispatch via AbGhostDriver Concept) --------------

func wrapAngleF(a: float32): float32 {.inline.} =
  let piF = float32(PI)
  let twoPi = 2.0'f32 * piF
  result = a
  while result > piF:  result -= twoPi
  while result < -piF: result += twoPi

proc actGhost*(d: AbNaiveGhost; w: ClientWorld; wpIdx: int): array[2, float32] =
  let t = w.tanks[0]
  let fwd = rotVec(t.q, v3(1.0'f32, 0.0'f32, 0.0'f32))
  let yaw = float32(arctan2(float64(fwd.z), float64(fwd.x)))
  let des = float32(arctan2(float64(AbLoopZ[wpIdx] - t.pos.z), float64(AbLoopX[wpIdx] - t.pos.x)))
  let err = wrapAngleF(des - yaw)
  let base = d.vel * clampF(float32(cos(float64(err))), 0.15'f32, 1.0'f32)
  let turn = clampF(err * d.steerGain, -d.vel, d.vel)
  result = [clampF(base + turn, -d.vel, d.vel), clampF(base - turn, -d.vel, d.vel)]

proc actGhost*(d: AbPpoGhost; w: ClientWorld; wpIdx: int): array[2, float32] =
  var obs = default(array[DuelObsDim, float32])
  let nextWp = (wpIdx + 1) mod 4
  buildRaceObs(w.grid, w.tanks[0], AbLoopX[wpIdx], AbLoopZ[wpIdx],
               AbLoopX[nextWp], AbLoopZ[nextWp], obs)
  result = inferDeterministic(d.policy[], obs)

proc setAbTankPose(w: var ClientWorld; slot: int; x, z, yaw: float32) =
  var h, soft, rut = 0.0'f32
  sampleSoilObs(w.grid, x, z, h, soft, rut)
  let halfY = -0.5 * float64(yaw)
  w.tanks[slot] = Tank3D(
    pos: v3(x, h + 1.05'f32, z),
    vel: v3(0.0'f32, 0.0'f32, 0.0'f32),
    q: Quat(x: 0.0'f32, y: float32(sin(halfY)), z: 0.0'f32, w: float32(cos(halfY))),
    angVel: v3(0.0'f32, 0.0'f32, 0.0'f32),
    leftSpin: 0.0'f32, rightSpin: 0.0'f32,
    bellyDrag: 0.0'f32, avgRutUnder: 0.0'f32,
    flipped: false
  )
  w.turretYaw[slot] = -yaw
  w.turretPitch[slot] = 0.04'f32

func reachedAbWp(w: ClientWorld; wpIdx: int): bool {.inline.} =
  let dx = AbLoopX[wpIdx] - w.tanks[0].pos.x
  let dz = AbLoopZ[wpIdx] - w.tanks[0].pos.z
  dx * dx + dz * dz <= AbWpRadius * AbWpRadius

proc resetAbWorld(w: var ClientWorld; cfg: TerrainConfig; centerZ, startX, startZ: float32) =
  zeroObj(w)
  w.soilParams = defaultSoilParams()
  w.winner = -1'i8
  initFlatSoil(w.grid, 2.0'f32)
  initSoftStrip(w.grid, cfg, centerZ)
  setAbTankPose(w, 0, startX, startZ, 0.0'f32)
  setAbTankPose(w, 1, 5.0'f32, 5.0'f32, 0.0'f32)

proc bakeGhostSnapshot*[D: AbGhostDriver](
  cfg: TerrainConfig; ghost: D; centerZ, startX, startZ: float32
): ClientWorld =
  ## Runs 3 ghost laps to carve realistic ruts/berms, then resets tank to start
  ## while preserving SoilGrid and keeping audio backlog empty.
  result = default(ClientWorld)
  resetAbWorld(result, cfg, centerZ, startX, startZ)
  var dummyQ = default(AudioQueue)
  let idleInp = default(NetInput)
  var lap, ticks = 0
  var wpIdx = 1

  while ticks < BakeMaxTicks and lap < BakeLaps:
    let vel = ghost.actGhost(result, wpIdx)
    let inp0 = packInput(vel[0] / AbMaxTrackVel, vel[1] / AbMaxTrackVel,
                         Radians(0.0'f32), false, false, false)
    stepClientWorld(result, inp0, idleInp, dummyQ, isResim = true)
    ticks += 1
    if reachedAbWp(result, wpIdx):
      wpIdx = (wpIdx + 1) mod 4
      if wpIdx == 1:
        lap += 1

  setAbTankPose(result, 0, startX, startZ, 0.0'f32)
  setAbTankPose(result, 1, 5.0'f32, 5.0'f32, 0.0'f32)
  result.frame = 0'i32
  result.gateIdx = [0'i32, 0'i32]
  result.finishFrame = [0'i32, 0'i32]
  result.winner = -1'i8

# --- Catch-Trial Minimum Spacing Helpers -----------------------------------

func sameMatchup(a, b: AbPair): bool {.inline.} =
  (a.slotA == b.slotA and a.slotB == b.slotB) or
    (a.slotA == b.slotB and a.slotB == b.slotA)

func isWellSpaced*(pairs: openArray[AbPair]; idx, gap: int): bool =
  let lo = max(0, idx - gap)
  let hi = min(pairs.len - 1, idx + gap)
  for k in lo .. hi:
    if k != idx and sameMatchup(pairs[idx], pairs[k]):
      return false
  result = true

proc swapPairElems(pairs: var seq[AbPair]; i, j: int) {.inline.} =
  let tmp = pairs[i]
  pairs[i] = pairs[j]
  pairs[j] = tmp

proc trySwapPair(pairs: var seq[AbPair]; i, j, gap: int): bool =
  if i == j: return false
  swapPairElems(pairs, i, j)
  let ok = isWellSpaced(pairs, i, gap) and isWellSpaced(pairs, j, gap)
  if not ok:
    swapPairElems(pairs, i, j)
  result = ok

proc relocateCatch(pairs: var seq[AbPair]; i, gap: int) =
  for j in 0 ..< pairs.len:
    if trySwapPair(pairs, i, j, gap):
      return

proc spaceCatchPass(pairs: var seq[AbPair]; gap: int) =
  for i in 0 ..< pairs.len:
    if pairs[i].isCatch and not isWellSpaced(pairs, i, gap):
      relocateCatch(pairs, i, gap)

proc spaceCatchTrials*(pairs: var seq[AbPair]; minGap = 3) =
  ## Separates inverted catch trials from their original matchup by at least `minGap`.
  let gap = min(minGap, max(1, pairs.len div 3))
  spaceCatchPass(pairs, gap)
  spaceCatchPass(pairs, gap)

# --- Schedule Generation, Slot Swapping & Voting ---------------------------

proc loadParetoConfigs(path: string): seq[TerrainConfig] =
  try:
    var tree = parseJson(readFile(path))
    result = fromJson(tree, seq[TerrainConfig])
  except:
    result = @[]

proc persistVotes(path: string; votes: seq[AbVote]) =
  var tree = toJson(votes)
  try:
    writeFile(path, $tree)
  except:
    echo "WARN: failed to write A/B votes to ", path

proc buildAbSchedule(n: int; rng: var Rand): seq[AbPair] =
  result = @[]
  for i in 0 ..< n:
    for j in (i + 1) ..< n:
      let flip = rng.rand(1) == 1
      result.add(AbPair(
        slotA: int32(if flip: j else: i),
        slotB: int32(if flip: i else: j),
        isCatch: false
      ))
  rng.shuffle(result)
  let catchN = min(CatchTrials, result.len)
  for k in 0 ..< catchN:
    let p = result[k]
    result.add(AbPair(slotA: p.slotB, slotB: p.slotA, isCatch: true))
  rng.shuffle(result)
  spaceCatchTrials(result)

proc initAbSession*[D: AbGhostDriver](
  paretoPath, outPath: string; ghost: D;
  centerZ: float32 = AbCenterZ; startX: float32 = AbStartX; startZ: float32 = AbStartZ;
  seed: int64 = 0xAB1234'i64
): AbSession =
  result = default(AbSession)
  result.configs = loadParetoConfigs(paretoPath)
  if result.configs.len < 2:
    echo "WARN: A/B session requires >= 2 configs in ", paretoPath, " (found ", result.configs.len, ")"
    return
  var rng = initRand(seed)
  result.outPath = outPath
  result.snapshots = newSeq[ClientWorld](result.configs.len)
  for i in 0 ..< result.configs.len:
    result.snapshots[i] = bakeGhostSnapshot(result.configs[i], ghost, centerZ, startX, startZ)
  result.pairs = buildAbSchedule(result.configs.len, rng)
  result.active = true

proc isDone*(s: AbSession): bool {.inline.} =
  not s.active or s.cursor >= s.pairs.len

proc activeCfgIdx*(s: AbSession; slot: int): int32 {.inline.} =
  if slot == 0: s.pairs[s.cursor].slotA else: s.pairs[s.cursor].slotB

proc swapSlot*(
  s: var AbSession; slot: int;
  curr, prev: var ClientWorld; heightfieldDirty: var bool
) =
  ## Instant ~1.2 us memcpy swap; mirrors prev = curr to prevent render smear.
  if s.isDone(): return
  let idx = int(s.activeCfgIdx(slot))
  copyWorld(curr, s.snapshots[idx])
  copyWorld(prev, curr)
  s.activeSlot = slot
  s.seenMask = s.seenMask or (1'u8 shl slot)
  heightfieldDirty = true

proc tickExposure*(s: var AbSession; dt: float32) {.inline.} =
  if not s.isDone():
    s.slotSecs[s.activeSlot] += dt

proc recordVote*(
  s: var AbSession; pickSlot: int;
  curr, prev: var ClientWorld; heightfieldDirty: var bool
) =
  if s.isDone() or s.seenMask != 0b11'u8: return
  let p = s.pairs[s.cursor]
  let winCfg = if pickSlot == 0: p.slotA else: p.slotB
  let losCfg = if pickSlot == 0: p.slotB else: p.slotA

  s.votes.add(AbVote(
    trialIdx: int32(s.cursor),
    winnerCfg: winCfg, loserCfg: losCfg,
    pickedSlot: if pickSlot == 0: "A" else: "B",
    loserTag: s.loserTag,
    secsA: s.slotSecs[0], secsB: s.slotSecs[1],
    isCatch: p.isCatch
  ))
  persistVotes(s.outPath, s.votes)

  s.cursor += 1
  s.seenMask = 0'u8
  s.slotSecs = [0.0'f32, 0.0'f32]
  s.loserTag = ""
  if not s.isDone():
    s.swapSlot(0, curr, prev, heightfieldDirty)

# --- Decomposed Bradley-Terry MAP Solver & Laplace Top-2 CI ----------------

func sigmoid(x: float64): float64 {.inline.} =
  if x >= 0.0: 1.0 / (1.0 + exp(-x))
  else:
    let ex = exp(x)
    ex / (1.0 + ex)

func normalCdf(z: float64): float64 {.inline.} =
  0.5 * (1.0 + erf(z / sqrt(2.0)))

func dotPrefix(L: openArray[float64]; rowA, rowB, count, n: int): float64 {.inline.} =
  result = 0.0
  for k in 0 ..< count:
    result += L[rowA * n + k] * L[rowB * n + k]

func choleskyCell(a, L: openArray[float64]; i, j, n: int): float64 {.inline.} =
  let rem = a[i * n + j] - dotPrefix(L, i, j, j, n)
  if i == j: sqrt(max(rem, 1e-12))
  else:      rem / L[j * n + j]

func cholesky(a: openArray[float64]; n: int): seq[float64] =
  result = newSeq[float64](n * n)
  for i in 0 ..< n:
    for j in 0 .. i:
      result[i * n + j] = choleskyCell(a, result, i, j, n)

func forwardRow(L, x: openArray[float64]; i, n: int): float64 {.inline.} =
  result = 0.0
  for j in 0 ..< i:
    result += L[i * n + j] * x[j]

func forwardSub(L, b: openArray[float64]; n: int): seq[float64] =
  result = newSeq[float64](n)
  for i in 0 ..< n:
    result[i] = (b[i] - forwardRow(L, result, i, n)) / L[i * n + i]

func backRow(L, x: openArray[float64]; i, n: int): float64 {.inline.} =
  result = 0.0
  for j in (i + 1) ..< n:
    result += L[j * n + i] * x[j]

func backSub(L, y: openArray[float64]; n: int): seq[float64] =
  result = newSeq[float64](n)
  var i = n - 1
  while i >= 0:
    result[i] = (y[i] - backRow(L, result, i, n)) / L[i * n + i]
    i -= 1

proc initBtPrior(g, H: var seq[float64]; theta: openArray[float64]; n: int) =
  for idx in 0 ..< (n * n):
    H[idx] = 0.0
  for i in 0 ..< n:
    g[i] = -BtRidgeLambda * theta[i]
    H[i * n + i] = BtRidgeLambda

proc accumBtPair(
  g, H: var seq[float64]; theta: openArray[float64];
  winMat: openArray[int32]; i, j, n: int
) =
  let wij = float64(winMat[i * n + j])
  let wji = float64(winMat[j * n + i])
  let nij = wij + wji
  if nij == 0.0: return
  let p = sigmoid(theta[i] - theta[j])
  let info = nij * p * (1.0 - p)
  g[i] += wij - nij * p
  g[j] += wji - nij * (1.0 - p)
  H[i * n + i] += info
  H[j * n + j] += info
  H[i * n + j] -= info
  H[j * n + i] -= info

proc buildBtSystem(
  g, H: var seq[float64]; theta: openArray[float64];
  winMat: openArray[int32]; n: int
) =
  initBtPrior(g, H, theta, n)
  for i in 0 ..< n:
    for j in (i + 1) ..< n:
      accumBtPair(g, H, theta, winMat, i, j, n)

proc applyBtStep(theta: var seq[float64]; delta: openArray[float64]): float64 =
  result = 0.0
  for i in 0 ..< delta.len:
    result = max(result, abs(delta[i]))
  let scale = if result > 2.0: 2.0 / result else: 1.0
  for i in 0 ..< theta.len:
    theta[i] += delta[i] * scale

proc fitBradleyTerry(winMat: openArray[int32]; n: int): BtFit =
  var theta = newSeq[float64](n)
  var g = newSeq[float64](n)
  var H = newSeq[float64](n * n)
  var L = newSeq[float64](n * n)
  for iter in 0 ..< BtMaxIters:
    buildBtSystem(g, H, theta, winMat, n)
    L = cholesky(H, n)
    let delta = backSub(L, forwardSub(L, g, n), n)
    if applyBtStep(theta, delta) < BtTol:
      break
  BtFit(theta: theta, cholH: L)

# --- Vote Tally, Catch Agreement, and Summary ------------------------------

func sameVoteMatchup(a, b: AbVote): bool {.inline.} =
  (a.winnerCfg == b.winnerCfg and a.loserCfg == b.loserCfg) or
    (a.winnerCfg == b.loserCfg and a.loserCfg == b.winnerCfg)

func matchesOriginalVote(votes: openArray[AbVote]; catchVote: AbVote): bool =
  for i in 0 ..< votes.len:
    let orig = votes[i]
    if not orig.isCatch and sameVoteMatchup(orig, catchVote):
      return orig.winnerCfg == catchVote.winnerCfg
  result = false

func calcCatchAgreement(votes: openArray[AbVote]): float32 =
  var total, agreed = 0
  for i in 0 ..< votes.len:
    if votes[i].isCatch:
      total += 1
      if matchesOriginalVote(votes, votes[i]):
        agreed += 1
  if total > 0: 100.0'f32 * float32(agreed) / float32(total)
  else: 100.0'f32

func tallyVotes(votes: openArray[AbVote]; n: int; includeCatch: bool): VoteTally =
  result = VoteTally(
    winMat: newSeq[int32](n * n),
    wins:   newSeq[int32](n),
    losses: newSeq[int32](n)
  )
  for i in 0 ..< votes.len:
    let v = votes[i]
    if not v.isCatch or includeCatch:
      let wi = int(v.winnerCfg)
      let li = int(v.loserCfg)
      result.winMat[wi * n + li] += 1'i32
      result.wins[wi] += 1'i32
      result.losses[li] += 1'i32

proc sortBtDesc(ranked: var seq[BtEntry]) =
  for i in 1 ..< ranked.len:
    let key = ranked[i]
    var j = i - 1
    while j >= 0 and ranked[j].theta < key.theta:
      ranked[j + 1] = ranked[j]
      j -= 1
    ranked[j + 1] = key

proc buildRankedEntries(theta: openArray[float64]; tally: VoteTally; n: int): seq[BtEntry] =
  result = newSeq[BtEntry](n)
  for i in 0 ..< n:
    result[i] = BtEntry(
      cfgIdx: int32(i),
      wins:   tally.wins[i],
      losses: tally.losses[i],
      theta:  float32(theta[i]),
      elo:    float32(1000.0 + EloScale * theta[i])
    )
  sortBtDesc(result)

func calcTopGapStats(theta, cholH: openArray[float64]; a, b, n: int): TopGapStats =
  var contrast = newSeq[float64](n)
  contrast[a] =  1.0
  contrast[b] = -1.0
  let y = forwardSub(cholH, contrast, n)
  var varDiff = 0.0
  for i in 0 ..< y.len:
    varDiff += y[i] * y[i]
  let se = sqrt(max(varDiff, 1e-12))
  let diff = theta[a] - theta[b]
  TopGapStats(
    winProb:    float32(sigmoid(diff)),
    ciLo:       float32(sigmoid(diff - 1.96 * se)),
    ciHi:       float32(sigmoid(diff + 1.96 * se)),
    confidence: float32(normalCdf(diff / se))
  )

proc summarize*(s: AbSession; includeCatch = false): AbSummary =
  result = default(AbSummary)
  let n = s.configs.len
  result.catchAgreePct = calcCatchAgreement(s.votes)
  result.topWinProb = 0.5'f32
  result.topConfidence = 0.5'f32
  if n == 0: return

  let tally = tallyVotes(s.votes, n, includeCatch)
  let fit = fitBradleyTerry(tally.winMat, n)
  result.ranked = buildRankedEntries(fit.theta, tally, n)
  if n >= 2:
    let a = int(result.ranked[0].cfgIdx)
    let b = int(result.ranked[1].cfgIdx)
    let gap = calcTopGapStats(fit.theta, fit.cholH, a, b, n)
    result.topWinProb = gap.winProb
    result.topWinCiLo = gap.ciLo
    result.topWinCiHi = gap.ciHi
    result.topConfidence = gap.confidence

# --- Formatting & Blind Dear ImGui HUD (-d:hud) ----------------------------

proc fmtFixed(v: float32; decimals: int): string =
  let scale = if decimals == 1: 10.0 else: 100.0
  let sInt = if decimals == 1: 10'i64 else: 100'i64
  let scaled = int64(round(float64(v) * scale))
  let neg = scaled < 0
  let mag = if neg: -scaled else: scaled
  let whole = mag div sInt
  let frac = mag mod sInt
  let pad = if decimals == 2 and frac < 10: "0" else: ""
  result = (if neg: "-" else: "") & $whole & "." & pad & $frac

when defined(hud):
  const AbTags = ["", "sinks", "snags", "stiff"]

  proc pctInt(p: float32): int {.inline.} =
    int(round(float64(p) * 100.0))

  proc drawAbSummaryHud(s: AbSession) =
    let sum = s.summarize()
    var hdr = "Complete! Catch-trial agreement: " & $int(round(float64(sum.catchAgreePct))) & "%"
    igTextUnformatted(toCString(hdr))
    if sum.ranked.len >= 2:
      var gapLine = "#1 vs #2 win prob: " & $pctInt(sum.topWinProb) & "% (95% CI " &
                    $pctInt(sum.topWinCiLo) & "-" & $pctInt(sum.topWinCiHi) &
                    "%) | Conf #1 > #2: " & $pctInt(sum.topConfidence) & "%"
      igTextUnformatted(toCString(gapLine))
    igSeparator()
    for i in 0 ..< sum.ranked.len:
      let e = sum.ranked[i]
      let c = s.configs[int(e.cfgIdx)]
      var row = "#" & $e.cfgIdx & " | Elo " & $int(round(float64(e.elo))) & " (" &
                $e.wins & "-" & $e.losses & ") | W=" & fmtFixed(c.stripWidth, 1) &
                " E=" & fmtFixed(c.edgeWidth, 1) & " S=" & fmtFixed(c.peakSoftness, 2) &
                " B=(" & fmtFixed(c.edgeBezierP1, 2) & "," & fmtFixed(c.edgeBezierP2, 2) & ")"
      igTextUnformatted(toCString(row))

  proc drawAbTagRow(s: var AbSession) =
    igTextUnformatted("Optional loser tag:")
    for i in 0 ..< AbTags.len:
      let t = AbTags[i]
      let label = if t.len == 0: "none" else: t
      var marked = if s.loserTag == t: "[" & label & "]" else: label
      if igButton(toCString(marked)): s.loserTag = t
      if i + 1 < AbTags.len: igSameLine()

  proc drawAbHud*(
    s: var AbSession; curr, prev: var ClientWorld; heightfieldDirty: var bool
  ) =
    if not s.active: return
    igSetNextWindowPos(390.0'f32, 14.0'f32)
    igSetNextWindowSize(460.0'f32, 270.0'f32)
    uiWindow("Blind Terrain A/B"):
      if s.isDone():
        drawAbSummaryHud(s)
      else:
        let activeCh = if s.activeSlot == 0: "A" else: "B"
        let elapsed = s.slotSecs[s.activeSlot]
        var tLine = "Trial " & $(s.cursor + 1) & " / " & $s.pairs.len & "   Active: [" & activeCh & "]"
        var eLine = "Drive time: " & fmtFixed(elapsed, 1) & "s / " & $int(SlotCapSecs) & "s"
        igTextUnformatted(toCString(tLine))
        igTextUnformatted(toCString(eLine))
        if elapsed >= SlotCapSecs:
          igTextUnformatted("Switch slots or vote.")

        if igButton("[1] Load A"): s.swapSlot(0, curr, prev, heightfieldDirty)
        igSameLine()
        if igButton("[2] Load B"): s.swapSlot(1, curr, prev, heightfieldDirty)
        igSameLine()
        if igButton("[R] Reset"): s.swapSlot(s.activeSlot, curr, prev, heightfieldDirty)

        igSeparator()
        drawAbTagRow(s)
        igSeparator()
        if s.seenMask == 0b11'u8:
          if igButton("[Left] Vote A"): s.recordVote(0, curr, prev, heightfieldDirty)
          igSameLine()
          if igButton("[Right] Vote B"): s.recordVote(1, curr, prev, heightfieldDirty)
        else:
          igTextUnformatted("Drive both A and B to unlock voting.")
