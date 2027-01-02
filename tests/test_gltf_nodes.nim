# Wave 3 Track A Regression Suite (#100 & #101)
# Verifies:
#   - #100: Accurate per-node glTF load vs procedural fallback reporting for
#           Hull, Turret, and Barrel (full, partial, malformed, missing, --no-gltf)
#           without silent fallback or false hull-only success summaries.
#   - #101: Hard CI gate (--require-gltf) passes on bundled assets/tank.glb
#           and exits non-zero on partial, malformed, missing, or --no-gltf inputs.

{.passC: "-ffp-contract=off".}

import std / [syncio]
import engine/platform/cgltf, game/client/tank_client

proc cSystem(cmd: cstring): cint {.importc: "system", header: "<stdlib.h>".}
proc cRemove(path: cstring): cint {.importc: "remove", header: "<stdio.h>".}

proc check(cond: bool; msg: string) =
  if not cond:
    echo "FAIL: ", msg
    quit(1)

proc fileExists(path: string): bool =
  var f: File = default(File)
  if open(f, path, fmRead):
    f.close()
    return true
  result = false

proc fileNonEmpty(path: string): bool =
  var f: File = default(File)
  if not open(f, path, fmRead): return false
  var sz = 0'i64
  try:
    setFilePos(f, 0'i64, fspEnd)
    sz = getFilePos(f)
  except:
    sz = 0'i64
  f.close()
  result = sz > 0'i64

proc removeIfExists(path: string) =
  var p = path
  discard cRemove(toCString(p))

proc runShellStatus(cmd: string): int =
  var c = cmd
  int(cSystem(toCString(c)))

proc readLogText(path: string): string =
  try: result = readFile(path)
  except: result = ""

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

proc putLe32(buf: var seq[uint8]; off: int; v: uint32) =
  buf[off + 0] = uint8(v and 0xFF'u32)
  buf[off + 1] = uint8((v shr 8) and 0xFF'u32)
  buf[off + 2] = uint8((v shr 16) and 0xFF'u32)
  buf[off + 3] = uint8((v shr 24) and 0xFF'u32)

proc putF32Le(buf: var seq[uint8]; off: int; val: float32) =
  var x = val
  let bits = cast[ptr uint32](addr x)[]
  putLe32(buf, off, bits)

proc writeGlbFixture(path, jsonStr: string; verts: openArray[float32];
                     truncateBytes: int = 0) =
  let jlen = jsonStr.len
  let jpad = (jlen + 3) and (not 3)
  let blen = verts.len * 4
  let bpad = (blen + 3) and (not 3)
  let total = 12 + 8 + jpad + (if blen > 0: 8 + bpad else: 0)
  var buf = newSeq[uint8](total)

  putLe32(buf, 0, 0x46546C67'u32) # "glTF"
  putLe32(buf, 4, 2'u32)
  putLe32(buf, 8, uint32(total))

  putLe32(buf, 12, uint32(jpad))
  putLe32(buf, 16, 0x4E4F534A'u32) # "JSON"
  for i in 0 ..< jlen:
    buf[20 + i] = uint8(ord(jsonStr[i]))
  for i in jlen ..< jpad:
    buf[20 + i] = uint8(ord(' '))

  if blen > 0:
    let boff = 20 + jpad
    putLe32(buf, boff + 0, uint32(bpad))
    putLe32(buf, boff + 4, 0x004E4942'u32) # "BIN\0"
    for i in 0 ..< verts.len:
      putF32Le(buf, boff + 8 + i * 4, verts[i])

  let writeLen = if truncateBytes < total: total - truncateBytes else: 0
  var f: File = default(File)
  check(open(f, path, fmWrite), "failed to create GLB fixture: " & path)
  if writeLen > 0:
    discard f.writeBuffer(addr buf[0], writeLen)
  f.close()

proc buildFixtures(partialPath, hullOnlyPath, mixedBadModePath, malformedPath: string) =
  let tri = [0.0'f32, 0.0'f32, 0.0'f32, 1.0'f32, 0.0'f32, 0.0'f32, 0.0'f32, 1.0'f32, 0.0'f32]
  let partialJson =
    "{\"asset\":{\"version\":\"2.0\"}," &
    "\"nodes\":[{\"name\":\"Hull\",\"mesh\":0},{\"name\":\"Barrel\",\"mesh\":0}]," &
    "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"mode\":4}]}]," &
    "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}]," &
    "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36}]," &
    "\"buffers\":[{\"byteLength\":36}]}"
  writeGlbFixture(partialPath, partialJson, tri)

  let hullOnlyJson =
    "{\"asset\":{\"version\":\"2.0\"}," &
    "\"nodes\":[{\"name\":\"Hull\",\"mesh\":0}]," &
    "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"mode\":4}]}]," &
    "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}]," &
    "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36}]," &
    "\"buffers\":[{\"byteLength\":36}]}"
  writeGlbFixture(hullOnlyPath, hullOnlyJson, tri)

  let mixedBadModeJson =
    "{\"asset\":{\"version\":\"2.0\"}," &
    "\"nodes\":[{\"name\":\"Hull\",\"mesh\":0},{\"name\":\"Turret\",\"mesh\":1},{\"name\":\"Barrel\",\"mesh\":0}]," &
    "\"meshes\":[" &
      "{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"mode\":4}]}," &
      "{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"mode\":1}]}" &
    "]," &
    "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}]," &
    "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36}]," &
    "\"buffers\":[{\"byteLength\":36}]}"
  writeGlbFixture(mixedBadModePath, mixedBadModeJson, tri)

  writeGlbFixture(malformedPath, hullOnlyJson, tri, truncateBytes = 20)

proc testProbeAndFormatting(partialPath, hullOnlyPath, mixedBadModePath,
                            malformedPath, missingPath: string) =
  echo "[Unit #100] Per-node glTF probe & report formatting..."

  # 1. Full bundled assets/tank.glb
  let repFull = probeTankGltfReport("assets/tank.glb")
  check(allGltfNodesLoaded(repFull) and anyGltfNodeLoaded(repFull) and not repFull.disabled,
        "assets/tank.glb must load all 3 nodes")
  check(repFull.hull.verts == 1464'u32 and repFull.turret.verts == 144'u32 and repFull.barrel.verts == 228'u32,
        "assets/tank.glb vertex counts mismatch")
  let txtFull = formatTankModelReport(repFull)
  check(txtFull == "Loaded glTF 2.0 articulated tank: assets/tank.glb (Hull=gltf(1464v), Turret=gltf(144v), Barrel=gltf(228v))",
        "unexpected full report: " & txtFull)

  # 2. Partial GLB (Hull + Barrel ok, Turret missing)
  let repPart = probeTankGltfReport(partialPath)
  check((not allGltfNodesLoaded(repPart)) and anyGltfNodeLoaded(repPart),
        "partial GLB must report partial (not all) loaded")
  check(repPart.hull.loaded and (not repPart.turret.loaded) and repPart.barrel.loaded,
        "partial GLB node booleans mismatch")
  check(repPart.turret.status == gltfErrNodeNotFound and repPart.turret.verts == 72'u32,
        "partial GLB missing turret status/verts mismatch")
  let txtPart = formatTankModelReport(repPart)
  check(containsSub(txtPart, "WARN: partial glTF 2.0 tank load"), "partial report missing WARN: " & txtPart)
  check(containsSub(txtPart, "Hull=gltf(3v)"), "partial report missing Hull=gltf(3v): " & txtPart)
  check(containsSub(txtPart, "Turret=procedural(72v, node_not_found)"), "partial report missing Turret reason: " & txtPart)
  check(containsSub(txtPart, "Barrel=gltf(3v)"), "partial report missing Barrel=gltf(3v): " & txtPart)
  check(not containsSub(txtPart, "Loaded glTF 2.0 articulated tank"),
        "partial report must NEVER claim full glTF load: " & txtPart)

  # 3. Hull-only GLB (exact #100 bug: Hull ok, Turret & Barrel missing)
  let repHull = probeTankGltfReport(hullOnlyPath)
  check((not allGltfNodesLoaded(repHull)) and anyGltfNodeLoaded(repHull),
        "hull-only GLB must not be treated as full load")
  let txtHull = formatTankModelReport(repHull)
  check(containsSub(txtHull, "WARN: partial glTF 2.0 tank load"), "hull-only missing WARN: " & txtHull)
  check(containsSub(txtHull, "Turret=procedural(72v, node_not_found)") and
        containsSub(txtHull, "Barrel=procedural(72v, node_not_found)"),
        "hull-only missing Turret/Barrel reasons: " & txtHull)
  check(not containsSub(txtHull, "Loaded glTF 2.0 articulated tank"),
        "hull-only must NEVER claim full glTF load: " & txtHull)

  # 4. Partial GLB with unsupported primitive mode on Turret
  let repMode = probeTankGltfReport(mixedBadModePath)
  check((not allGltfNodesLoaded(repMode)) and repMode.turret.status == gltfErrUnsupportedPrimitive,
        "mixed bad-mode GLB should report gltfErrUnsupportedPrimitive on Turret")
  let txtMode = formatTankModelReport(repMode)
  check(containsSub(txtMode, "Turret=procedural(72v, unsupported_primitive_mode)"),
        "mixed bad-mode missing unsupported_primitive_mode reason: " & txtMode)

  # 5. Malformed GLB
  let repBad = probeTankGltfReport(malformedPath)
  check((not allGltfNodesLoaded(repBad)) and (not anyGltfNodeLoaded(repBad)),
        "malformed GLB must report zero nodes loaded")
  let txtBad = formatTankModelReport(repBad)
  check(containsSub(txtBad, "WARN: failed to load glTF 2.0 tank"), "malformed missing WARN: " & txtBad)
  check(containsSub(txtBad, "parse_error") or containsSub(txtBad, "buffer_load_error"),
        "malformed missing parse/buffer reason: " & txtBad)
  check(not containsSub(txtBad, "Loaded glTF 2.0 articulated tank"),
        "malformed must not claim full glTF load: " & txtBad)

  # 6. Missing file
  let repMiss = probeTankGltfReport(missingPath)
  check((not allGltfNodesLoaded(repMiss)) and (not anyGltfNodeLoaded(repMiss)),
        "missing file must report zero nodes loaded")
  check(repMiss.hull.status == gltfErrParse and repMiss.turret.status == gltfErrParse and
        repMiss.barrel.status == gltfErrParse, "missing file expected gltfErrParse")
  let txtMiss = formatTankModelReport(repMiss)
  check(containsSub(txtMiss, "WARN: failed to load glTF 2.0 tank") and
        containsSub(txtMiss, "Hull=procedural(252v, parse_error)") and
        containsSub(txtMiss, "Turret=procedural(72v, parse_error)") and
        containsSub(txtMiss, "Barrel=procedural(72v, parse_error)"),
        "missing file report mismatch: " & txtMiss)

  # 7. Disabled (--no-gltf)
  let repDis = probeTankGltfReport("")
  check(repDis.disabled and (not allGltfNodesLoaded(repDis)) and (not anyGltfNodeLoaded(repDis)),
        "disabled report flags mismatch")
  let txtDis = formatTankModelReport(repDis)
  check(containsSub(txtDis, "INFO: glTF tank loading disabled (--no-gltf)") and
        containsSub(txtDis, "Hull=procedural(252v, disabled)") and
        containsSub(txtDis, "Turret=procedural(72v, disabled)") and
        containsSub(txtDis, "Barrel=procedural(72v, disabled)"),
        "disabled report mismatch: " & txtDis)
  check((not containsSub(txtDis, "WARN:")) and (not containsSub(txtDis, "ERROR:")) and
        (not containsSub(txtDis, "Loaded glTF 2.0 articulated tank")),
        "disabled report must be INFO only, not WARN/ERROR/Loaded: " & txtDis)

  # 8. mergeNodeOutcome preserves failure if either human or AI load fails
  let okOut = GltfNodeOutcome(loaded: true, status: gltfOk, verts: 1464'u32)
  let errOut = GltfNodeOutcome(loaded: false, status: gltfErrAlloc, verts: 252'u32)
  let m1 = mergeNodeOutcome(okOut, errOut)
  let m2 = mergeNodeOutcome(errOut, okOut)
  check((not m1.loaded) and m1.status == gltfErrAlloc and (not m2.loaded) and m2.status == gltfErrAlloc,
        "mergeNodeOutcome must surface failure from either side")
  echo "  PASS [Unit #100]"

proc runOffscreenCase(extraArgs, ppmPath, logPath: string): tuple[rc: int, log: string] =
  removeIfExists(ppmPath)
  removeIfExists(logPath)
  let cmd = "SDL_VIDEODRIVER=offscreen ./build/tank_client --cam:overview --headless-shot:" &
            ppmPath & " --steps:5 " & extraArgs & " > " & logPath & " 2>&1"
  let rc = runShellStatus(cmd)
  let txt = readLogText(logPath)
  removeIfExists(logPath)
  result = (rc, txt)

proc testCliOffscreenGpu(partialPath, hullOnlyPath, malformedPath, missingPath: string) =
  echo "[CLI #100 & #101] Offscreen Vulkan render with full, partial, malformed, missing, --no-gltf, and --require-gltf..."
  check(fileExists("build/tank_client"), "build/tank_client must exist before running test_gltf_nodes")
  let ppm = "build/test_gltf_nodes_shot.ppm"
  let log = "build/test_gltf_nodes_cli.log"

  # 1. Bundled assets/tank.glb with --require-gltf -> PASS (rc == 0, PPM created)
  let rFull = runOffscreenCase("--require-gltf", ppm, log)
  check(rFull.rc == 0, "bundled assets/tank.glb --require-gltf must succeed; log:\n" & rFull.log)
  check(fileNonEmpty(ppm), "bundled assets/tank.glb must produce non-empty PPM")
  check(containsSub(rFull.log, "Loaded glTF 2.0 articulated tank: assets/tank.glb (Hull=gltf(1464v), Turret=gltf(144v), Barrel=gltf(228v))"),
        "bundled assets/tank.glb missing exact per-node report:\n" & rFull.log)

  # 2. Partial GLB (missing Turret) without --require-gltf -> fallback succeeds, accurate WARN
  let rPart = runOffscreenCase("--model:" & partialPath, ppm, log)
  check(rPart.rc == 0 and fileNonEmpty(ppm), "partial GLB without --require-gltf must still render fallback; log:\n" & rPart.log)
  check(containsSub(rPart.log, "WARN: partial glTF 2.0 tank load") and
        containsSub(rPart.log, "Hull=gltf(3v)") and
        containsSub(rPart.log, "Turret=procedural(72v, node_not_found)") and
        containsSub(rPart.log, "Barrel=gltf(3v)") and
        (not containsSub(rPart.log, "Loaded glTF 2.0 articulated tank")),
        "partial GLB log mismatch:\n" & rPart.log)

  # 3. Partial GLB (missing Turret) WITH --require-gltf -> FAIL non-zero, no PPM written
  let rPartReq = runOffscreenCase("--model:" & partialPath & " --require-gltf", ppm, log)
  check(rPartReq.rc != 0, "partial GLB with --require-gltf must exit non-zero")
  check(not fileExists(ppm), "partial GLB with --require-gltf must not create PPM")
  check(containsSub(rPartReq.log, "WARN: partial glTF 2.0 tank load") and
        containsSub(rPartReq.log, "ERROR: --require-gltf failed"),
        "partial GLB --require-gltf missing diagnostics:\n" & rPartReq.log)

  # 4. Hull-only GLB without and with --require-gltf (exact #100 regression)
  let rHull = runOffscreenCase("--model:" & hullOnlyPath, ppm, log)
  check(rHull.rc == 0 and fileNonEmpty(ppm), "hull-only GLB without --require-gltf must render fallback")
  check(containsSub(rHull.log, "WARN: partial glTF 2.0 tank load") and
        (not containsSub(rHull.log, "Loaded glTF 2.0 articulated tank")),
        "hull-only GLB must never claim full glTF load:\n" & rHull.log)

  let rHullReq = runOffscreenCase("--model:" & hullOnlyPath & " --require-gltf", ppm, log)
  check(rHullReq.rc != 0 and (not fileExists(ppm)), "hull-only GLB with --require-gltf must fail cleanly")

  # 5. Malformed GLB without and with --require-gltf
  let rBad = runOffscreenCase("--model:" & malformedPath, ppm, log)
  check(rBad.rc == 0 and fileNonEmpty(ppm), "malformed GLB without --require-gltf must render fallback")
  check(containsSub(rBad.log, "WARN: failed to load glTF 2.0 tank") and
        (containsSub(rBad.log, "parse_error") or containsSub(rBad.log, "buffer_load_error")) and
        (not containsSub(rBad.log, "Loaded glTF 2.0 articulated tank")),
        "malformed GLB log mismatch:\n" & rBad.log)

  let rBadReq = runOffscreenCase("--model:" & malformedPath & " --require-gltf", ppm, log)
  check(rBadReq.rc != 0 and (not fileExists(ppm)) and
        containsSub(rBadReq.log, "ERROR: --require-gltf failed"),
        "malformed GLB with --require-gltf must exit non-zero without PPM")

  # 6. Missing file without and with --require-gltf
  let rMiss = runOffscreenCase("--model:" & missingPath, ppm, log)
  check(rMiss.rc == 0 and fileNonEmpty(ppm), "missing GLB without --require-gltf must render fallback")
  check(containsSub(rMiss.log, "WARN: failed to load glTF 2.0 tank") and
        containsSub(rMiss.log, "parse_error") and
        (not containsSub(rMiss.log, "Loaded glTF 2.0 articulated tank")),
        "missing GLB log mismatch:\n" & rMiss.log)

  let rMissReq = runOffscreenCase("--model:" & missingPath & " --require-gltf", ppm, log)
  check(rMissReq.rc != 0 and (not fileExists(ppm)) and
        containsSub(rMissReq.log, "ERROR: --require-gltf failed"),
        "missing GLB with --require-gltf must exit non-zero without PPM")

  # 7. --no-gltf without and with --require-gltf
  let rNo = runOffscreenCase("--no-gltf", ppm, log)
  check(rNo.rc == 0 and fileNonEmpty(ppm), "--no-gltf must render procedural geometry cleanly")
  check(containsSub(rNo.log, "INFO: glTF tank loading disabled (--no-gltf)") and
        containsSub(rNo.log, "Hull=procedural(252v, disabled)") and
        (not containsSub(rNo.log, "WARN:")) and
        (not containsSub(rNo.log, "ERROR:")) and
        (not containsSub(rNo.log, "Loaded glTF 2.0 articulated tank")),
        "--no-gltf log mismatch:\n" & rNo.log)

  let rNoReq = runOffscreenCase("--no-gltf --require-gltf", ppm, log)
  check(rNoReq.rc != 0 and (not fileExists(ppm)) and
        containsSub(rNoReq.log, "ERROR: --require-gltf failed"),
        "--no-gltf with --require-gltf must exit non-zero without PPM")

  # 8. Headless non-GPU mode with --require-gltf also enforces asset loading
  removeIfExists(log)
  let rcHok = runShellStatus("./build/tank_client --headless --max-frames:2 --require-gltf > " & log & " 2>&1")
  let txtHok = readLogText(log)
  check(rcHok == 0 and containsSub(txtHok, "Loaded glTF 2.0 articulated tank: assets/tank.glb"),
        "headless --require-gltf on assets/tank.glb must pass:\n" & txtHok)
  let rcHbad = runShellStatus("./build/tank_client --headless --max-frames:2 --model:" & missingPath & " --require-gltf > " & log & " 2>&1")
  let txtHbad = readLogText(log)
  removeIfExists(log)
  check(rcHbad != 0 and containsSub(txtHbad, "ERROR: --require-gltf failed"),
        "headless --require-gltf on missing GLB must exit non-zero:\n" & txtHbad)

  removeIfExists(ppm)
  echo "  PASS [CLI #100 & #101]"

proc main() =
  let partialPath = "build/test_gltf_partial_no_turret.glb"
  let hullOnlyPath = "build/test_gltf_hull_only.glb"
  let mixedBadModePath = "build/test_gltf_mixed_bad_mode.glb"
  let malformedPath = "build/test_gltf_malformed.glb"
  let missingPath = "build/does_not_exist_gltf_100.glb"
  removeIfExists(missingPath)
  buildFixtures(partialPath, hullOnlyPath, mixedBadModePath, malformedPath)

  testProbeAndFormatting(partialPath, hullOnlyPath, mixedBadModePath, malformedPath, missingPath)
  testCliOffscreenGpu(partialPath, hullOnlyPath, malformedPath, missingPath)

  removeIfExists(partialPath)
  removeIfExists(hullOnlyPath)
  removeIfExists(mixedBadModePath)
  removeIfExists(malformedPath)
  echo "ALL GLTF NODE REPORTING & CI GATE TESTS PASSED (#100 & #101)!"

main()
