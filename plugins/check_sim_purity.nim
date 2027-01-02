# Nimony 6.0.0 NIF Compiler Plugin: Deterministic Headless Sim Purity Verifier
#
# Invoked automatically during compilation via:
#   template deterministicSim(body: typed) {.plugin: "plugins/check_sim_purity".}
#
# Scope & boundaries (tree-local syntactic/symbol check, NOT whole-program purity):
# - Walks the immediate typed NIF AST of `body` (after template expansion,
#   before `{.inline.}` expansion) and emits a compile-time error on any direct
#   `CallX` or `CmdX` call whose resolved callee symbol basename is in `ForbiddenCalls`.
# - Does NOT inspect bodies of called helper procs (same-module or imported modules
#   such as `tank3d_core.nim`), does NOT resolve indirect calls through proc variables,
#   does NOT perform transitive type validation, and does NOT ban `add` or permitted
#   low-level C helpers like `memcpy`/`memset`.

import plugins

const ForbiddenCalls = [
  # Dynamic heap allocation / resizing
  "alloc", "alloc0", "allocShared", "allocShared0", "realloc",
  "newSeq", "setLen", "newString", "newStringOfCap",
  # Non-deterministic randomness & wall-clock time
  "rand", "randomize", "SDL_GetTicks", "epochTime", "getTime",
  # Presentation, HUD, audio & stdout side effects
  "SDL_AcquireGPUCommandBuffer", "SDL_UploadToGPUTexture", "SDL_BeginGPURenderPass",
  "igNewFrame", "igPrepareDrawData", "ma_shim_voice_start",
  "echo", "write", "writeLine"
]

proc isForbidden(name: string): bool =
  for f in ForbiddenCalls:
    if name == f:
      return true
  result = false

proc scanNif(n: NifCursor): NifBuilder =
  if n.exprKind == CallX or n.exprKind == CmdX:
    let fn = if n.exprKind == CallX: asCall(n).fn else: firstChild(n)
    if fn.kind == Symbol:
      let bn = symBasename(fn.symId)
      if isForbidden(bn):
        return errorTree("deterministicSim violation: forbidden call '" & bn & "' inside headless simulation", n)
  for child in n.children:
    let err = scanNif(child)
    if not err.isEmpty:
      return err
  result = createTree()

proc transform(input: NifCursor): NifBuilder =
  var body = callArgs(input)
  let err = scanNif(body)
  if not err.isEmpty:
    return err
  result = createTree()
  result.takeTree body

saveTree transform(loadPluginInput())
