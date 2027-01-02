# Nimony Reference Runner for Browser play.html Terrain Physics Parity (#68)
# Executes fixed deterministic scenarios through the real `tank3d_core`,
# `client_sim`, and `ppo_policy` modules and emits JSON to stdout for
# `tests/test_play_html.mjs`. Strict non-nil pointers (zero `lenientnils`).

{.passC: "-ffp-contract=off".}

import std / [syncio, math]
import game/sim/tank3d_core, game/sim/client_sim, training/ppo_policy

proc emitF32(x: float32) {.inline.} =
  stdout.write($float64(x))

proc emitF32Array(arr: openArray[float32]) =
  stdout.write("[")
  for i in 0 ..< arr.len:
    if i > 0: stdout.write(",")
    emitF32(arr[i])
  stdout.write("]")

proc emitVec3(v: Vec3) =
  stdout.write("{\"x\":"); emitF32(v.x)
  stdout.write(",\"y\":"); emitF32(v.y)
  stdout.write(",\"z\":"); emitF32(v.z)
  stdout.write("}")

proc emitQuat(q: Quat) =
  stdout.write("{\"x\":"); emitF32(q.x)
  stdout.write(",\"y\":"); emitF32(q.y)
  stdout.write(",\"z\":"); emitF32(q.z)
  stdout.write(",\"w\":"); emitF32(q.w)
  stdout.write("}")

proc emitTank(t: Tank3D) =
  stdout.write("{\"pos\":"); emitVec3(t.pos)
  stdout.write(",\"vel\":"); emitVec3(t.vel)
  stdout.write(",\"q\":"); emitQuat(t.q)
  stdout.write(",\"angVel\":"); emitVec3(t.angVel)
  stdout.write(",\"leftSpin\":"); emitF32(t.leftSpin)
  stdout.write(",\"rightSpin\":"); emitF32(t.rightSpin)
  stdout.write(",\"bellyDrag\":"); emitF32(t.bellyDrag)
  stdout.write(",\"avgRutUnder\":"); emitF32(t.avgRutUnder)
  stdout.write(",\"flipped\":")
  stdout.write(if t.flipped: "true" else: "false")
  stdout.write("}")

proc emitSoilSample(g: SoilGrid; wx, wz: float32) =
  var h, soft, rut = 0.0'f32
  var n = v3(0.0'f32, 1.0'f32, 0.0'f32)
  sampleSoil(g, wx, wz, h, soft, rut, n)
  stdout.write("{\"h\":"); emitF32(h)
  stdout.write(",\"soft\":"); emitF32(soft)
  stdout.write(",\"rut\":"); emitF32(rut)
  stdout.write(",\"n\":"); emitVec3(n)
  stdout.write("}")

proc emitGridArrays(g: SoilGrid) =
  stdout.write("\"height\":"); emitF32Array(g.height)
  stdout.write(",\"rutDepth\":"); emitF32Array(g.rutDepth)
  stdout.write(",\"softness\":"); emitF32Array(g.softness)

proc initFlatGrid(g: var SoilGrid; baseH, soft: float32) =
  for i in 0 ..< GridCells:
    g.height[i] = baseH
    g.baseHeight[i] = baseH
    g.softness[i] = soft
    g.rutDepth[i] = 0.0'f32

proc makeSpawnTank(g: SoilGrid; x, z: float32; yOffset: float32 = 1.05'f32): Tank3D =
  var h, soft, rut = 0.0'f32
  var n = v3(0.0'f32, 1.0'f32, 0.0'f32)
  sampleSoil(g, x, z, h, soft, rut, n)
  result = default(Tank3D)
  result.pos = v3(x, h + yOffset, z)
  result.q = Quat(x: 0.0'f32, y: 0.0'f32, z: 0.0'f32, w: 1.0'f32)

proc emitFlatSoilScenario() =
  var flatG = default(SoilGrid)
  initFlatGrid(flatG, 2.0'f32, 0.65'f32)
  var tk = makeSpawnTank(flatG, 32.2'f32, 24.3'f32)
  var carved = 0.0'f32
  var maxRut = 0.0'f32
  for step in 0 ..< 30:
    stepTank3D(flatG, tk, 0.0'f32, 0.0'f32, carved, maxRut)

  var circG = default(SoilGrid)
  var rng = 1'u64
  initCircuit(circG, rng, 0'i32)
  const Probes: array[8, array[2, float32]] = [
    [32.0'f32, 24.0'f32], [50.25'f32, 24.75'f32],
    [13.4'f32, 23.6'f32], [30.5'f32, 8.8'f32],
    [48.0'f32, 11.5'f32], [17.3'f32, 36.2'f32],
    [0.1'f32, 0.1'f32], [63.5'f32, 47.5'f32]
  ]
  stdout.write("\"flat_soil\":{\"tank\":"); emitTank(tk)
  stdout.write(",\"carvedTotal\":"); emitF32(carved)
  stdout.write(",\"maxRut\":"); emitF32(maxRut)
  stdout.write(",\"probes\":[")
  for i in 0 ..< Probes.len:
    if i > 0: stdout.write(",")
    emitSoilSample(circG, Probes[i][0], Probes[i][1])
  stdout.write("]}")

proc emitRepeatedRutScenario() =
  var g = default(SoilGrid)
  var rng = 1'u64
  initCircuit(g, rng, 0'i32)
  var carved = 0.0'f32
  var maxRut = 0.0'f32
  for p in 0 ..< 20:
    var h, soft, rut = 0.0'f32
    var n = v3(0.0'f32, 1.0'f32, 0.0'f32)
    sampleSoil(g, 50.0'f32, 24.0'f32, h, soft, rut, n)
    let sx = if (p and 1) == 0: 0.0'f32 else: 0.7'f32
    let sz = if (p and 1) == 0: 1.0'f32 else: 0.7'f32
    carveMultiPassRut(g, 50.0'f32, 24.0'f32, 9000.0'f32 + float32(p) * 450.0'f32,
                      0.5'f32 + float32(p) * 0.35'f32, soft, sx, sz, carved, maxRut)
  for p in 0 ..< 10:
    var h, soft, rut = 0.0'f32
    var n = v3(0.0'f32, 1.0'f32, 0.0'f32)
    sampleSoil(g, 50.0'f32, 24.0'f32, h, soft, rut, n)
    carveMultiPassRut(g, 50.0'f32, 24.0'f32, 18000.0'f32, 8.0'f32, soft,
                      0.1'f32, 0.1'f32, carved, maxRut)
  for p in 0 ..< 10:
    var h, soft, rut = 0.0'f32
    var n = v3(0.0'f32, 1.0'f32, 0.0'f32)
    sampleSoil(g, 32.0'f32, 11.5'f32, h, soft, rut, n)
    carveMultiPassRut(g, 32.0'f32, 11.5'f32, 12000.0'f32, 3.5'f32, soft,
                      -0.8'f32, 0.0'f32, carved, maxRut)

  stdout.write("\"repeated_rut_berm\":{\"carvedTotal\":"); emitF32(carved)
  stdout.write(",\"maxRut\":"); emitF32(maxRut)
  stdout.write(","); emitGridArrays(g)
  stdout.write("}")

proc emitCrateringScenario() =
  var w = default(ClientWorld)
  initClientWorld(w, 0'i32, false)
  blastCrater(w, 48.25'f32, 11.75'f32)
  blastCrater(w, 50.4'f32, 24.6'f32)
  blastCrater(w, 48.6'f32, 12.1'f32)

  const Probes: array[4, array[2, float32]] = [
    [48.25'f32, 11.75'f32], [48.6'f32, 12.1'f32],
    [51.2'f32, 11.75'f32], [50.4'f32, 27.6'f32]
  ]
  stdout.write("\"cratering\":{\"carvedTotal\":"); emitF32(w.carvedTotal)
  stdout.write(",\"maxRut\":"); emitF32(w.maxRut)
  stdout.write(",\"probes\":[")
  for i in 0 ..< Probes.len:
    if i > 0: stdout.write(",")
    emitSoilSample(w.grid, Probes[i][0], Probes[i][1])
  stdout.write("],"); emitGridArrays(w.grid)
  stdout.write("}")

proc emitBellyContactScenario() =
  var g = default(SoilGrid)
  initFlatGrid(g, 2.0'f32, 0.80'f32)
  var tk = makeSpawnTank(g, 32.0'f32, 24.0'f32, yOffset = 0.20'f32)
  var carved = 0.0'f32
  var maxRut = 0.0'f32
  stepTank3D(g, tk, 0.8'f32, 0.6'f32, carved, maxRut)
  let after1 = tk
  for step in 1 ..< 25:
    stepTank3D(g, tk, 0.8'f32, 0.6'f32, carved, maxRut)

  stdout.write("\"belly_contact\":{\"step1\":"); emitTank(after1)
  stdout.write(",\"step25\":"); emitTank(tk)
  stdout.write(",\"carvedTotal\":"); emitF32(carved)
  stdout.write(",\"maxRut\":"); emitF32(maxRut)
  stdout.write("}")

proc scriptedInput(tick, slot: int): NetInput =
  if tick < 20:
    if slot == 0: packInput(0.9'f32, 0.7'f32, Radians(0.0'f32), tick == 5, false, false)
    else: packInput(0.75'f32, 0.85'f32, Radians(0.15'f32), tick == 12, false, false)
  elif tick < 40:
    if slot == 0: packInput(0.85'f32, 0.35'f32, Radians(-0.2'f32), false, false, false)
    else: packInput(0.8'f32, 0.6'f32, Radians(0.0'f32), false, false, false)
  else:
    if slot == 0: packInput(-0.5'f32, 0.8'f32, Radians(0.3'f32), false, false, false)
    else: packInput(0.9'f32, 0.9'f32, Radians(-0.1'f32), false, false, false)

proc emitWorldTankExtras(w: ClientWorld; i: int) =
  stdout.write("{\"tank\":"); emitTank(w.tanks[i])
  stdout.write(",\"turretYaw\":"); emitF32(w.turretYaw[i])
  stdout.write(",\"turretPitch\":"); emitF32(w.turretPitch[i])
  stdout.write(",\"recoil\":"); emitF32(w.recoil[i])
  stdout.write(",\"fireCd\":"); stdout.write($w.fireCd[i])
  stdout.write(",\"gateIdx\":"); stdout.write($w.gateIdx[i])
  stdout.write("}")

proc emitMultiStepDriveScenario() =
  var w = default(ClientWorld)
  initClientWorld(w, 0'i32, false)
  var audioQ = default(AudioQueue)
  for tick in 0 ..< 60:
    let inp0 = scriptedInput(tick, 0)
    let inp1 = scriptedInput(tick, 1)
    stepClientWorld(w, inp0, inp1, audioQ, isResim = false)
    resetAudioQueue(audioQ)

  let obs0 = buildObsForTank(w, 0)
  let duelObs1 = buildDuelObs(w, 1)
  stdout.write("\"multi_step_drive\":{\"tanks\":[")
  emitWorldTankExtras(w, 0)
  stdout.write(",")
  emitWorldTankExtras(w, 1)
  stdout.write("],\"carvedTotal\":"); emitF32(w.carvedTotal)
  stdout.write(",\"maxRut\":"); emitF32(w.maxRut)
  stdout.write(",\"obs0\":"); emitF32Array(obs0)
  stdout.write(",\"duelObs1\":"); emitF32Array(duelObs1)
  stdout.write(","); emitGridArrays(w.grid)
  stdout.write("}")

proc main() =
  stdout.write("{")
  emitFlatSoilScenario()
  stdout.write(",")
  emitRepeatedRutScenario()
  stdout.write(",")
  emitCrateringScenario()
  stdout.write(",")
  emitBellyContactScenario()
  stdout.write(",")
  emitMultiStepDriveScenario()
  stdout.write("}\n")

main()
