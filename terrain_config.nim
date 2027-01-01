# terrain_config.nim — Compile-time enforced pure POD sim module
# Guarded by:
#   1. {.passC: "-ffp-contract=off".}       — deterministic FP (no FMA contraction drift)
#   2. {.push noSideEffect, raises: [].}    — forbids I/O, globals, exceptions & OOM paths
#   3. supportsCopyMem(TerrainConfig)       — forbids string/seq/ref/hooks (POD-only)
#   4. {.plugin: "plugins/check_sim_purity".} — module-wide POD, import allowlist & call purity

{.plugin: "plugins/check_sim_purity".}
{.passC: "-ffp-contract=off".}
{.push noSideEffect, raises: [].}

import std / typetraits
import tank3d_core

type
  TerrainConfig* = object
    stripWidth*: float32    # Core soft strip width in meters (cells)
    edgeWidth*: float32     # Bezier transition band width in meters
    peakSoftness*: float32  # Max SoilGrid.softness inside core strip [0..1]
    edgeBezierP1*: float32  # 1D Bezier control point 1 [0..1]
    edgeBezierP2*: float32  # 1D Bezier control point 2 [0..1]

when not supportsCopyMem(TerrainConfig):
  {.error: "TerrainConfig must remain trivially copyable, pointer-free POD".}

func evalCubicBezier1D*(t, p1, p2: float32): float32 {.inline.} =
  let u = clampF(t, 0.0'f32, 1.0'f32)
  let inv = 1.0'f32 - u
  result = (3.0'f32 * inv * inv * u * p1) +
           (3.0'f32 * inv * u * u * p2) +
           (u * u * u)

func initFlatSoil*(soil: var SoilGrid; baseH: float32 = 2.0'f32) =
  ## Initializes a flat baseline SoilGrid at elevation `baseH` with zero softness/ruts.
  for i in 0 ..< GridCells:
    soil.baseHeight[i] = baseH
    soil.height[i] = baseH
    soil.softness[i] = 0.0'f32
    soil.rutDepth[i] = 0.0'f32

func initSoftStrip*(soil: var SoilGrid; cfg: TerrainConfig; centerZ: float32) =
  ## Populates SoilGrid.softness with a longitudinal soft strip along X,
  ## centered at `centerZ`, with symmetric Bezier falloff along Z.
  let halfCore = cfg.stripWidth * 0.5'f32
  let invEdge = if cfg.edgeWidth > 1e-4'f32: 1.0'f32 / cfg.edgeWidth else: 0.0'f32

  for z in 0 ..< GridD:
    let dist = abs(float32(z) - centerZ)
    var factor = 0.0'f32
    if dist <= halfCore:
      factor = 1.0'f32
    elif invEdge > 0.0'f32 and dist < (halfCore + cfg.edgeWidth):
      # t = 1 at core boundary, 0 at outer hard-ground boundary
      let t = 1.0'f32 - ((dist - halfCore) * invEdge)
      factor = evalCubicBezier1D(t, cfg.edgeBezierP1, cfg.edgeBezierP2)

    let softVal = cfg.peakSoftness * factor
    for x in 0 ..< GridW:
      let idx = cellIdx(x, z)
      soil.softness[idx] = softVal
      soil.rutDepth[idx] = 0.0'f32
      soil.height[idx] = soil.baseHeight[idx]

{.pop.}
