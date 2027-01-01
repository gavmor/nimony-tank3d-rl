# Nimony 6.0.0 NIF Compiler Plugin: Deterministic Headless Sim Purity Verifier
#
# Invoked automatically during compilation via:
#   template deterministicSim(body: typed) {.plugin: "plugins/check_sim_purity".}
#
# Walks the typed NIF AST/IR of `body` and emits a hard compile-time error if
# any direct call touches heap allocation, non-deterministic RNG/clocks, or
# GPU/HUD/audio/stdout side effects.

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
  if n.exprKind == CallX:
    let call = asCall(n)
    if call.fn.kind == Symbol:
      let bn = symBasename(call.fn.symId)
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
