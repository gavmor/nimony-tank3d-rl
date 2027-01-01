# Compile-Time Strippable Dear ImGui (SDL3 + SDL_gpu3) Debug HUD
# Linked ONLY when `-d:hud` is defined (`make client-hud` / `make client-full`).
# Strict non-nil pointers (zero `lenientnils`): `dev`, `cmd`, `rp`, `ev` are guaranteed non-nil.
# Features:
#   - Move-only RAII HudCtx (`=wasMoved` + deleted `=copy` + `=destroy`)
#   - Scoped `uiWindow` / `uiId` / `uiTree` templates making mismatched ImGui stacks impossible
#   - Generic compile-time reflection `inspect[T: object]` via `fieldPairs`

when defined(macosx):
  {.passL: "-limgui_sdl3 -lSDL3 -lc++ -lm".}
else:
  {.passL: "-limgui_sdl3 -lSDL3 -lstdc++ -lm".}

import sdl3_gpu

proc igInitSdl3Gpu*(win: nil ptr SDL_Window; dev: ptr SDL_GPUDevice; colorFmt, depthFmt, w, h: cint; headless: bool): bool {.importc, cdecl.}
proc igShutdownSdl3Gpu*(headless: bool) {.importc, cdecl.}
proc igProcessSdlEvent*(ev: ptr SDL_Event) {.importc, cdecl.}
proc igNewFrame*(headless: bool; w, h: cint) {.importc, cdecl.}
proc igPrepareDrawData*(cmd: ptr SDL_GPUCommandBuffer) {.importc, cdecl.}
proc igRenderDrawData*(cmd: ptr SDL_GPUCommandBuffer; rp: ptr SDL_GPURenderPass) {.importc, cdecl.}

proc igBegin*(name: cstring): bool {.importc, cdecl.}
proc igEnd*() {.importc, cdecl.}
proc igSetNextWindowPos*(x, y: cfloat) {.importc, cdecl.}
proc igSetNextWindowSize*(w, h: cfloat) {.importc, cdecl.}
proc igPushIDStr*(id: cstring) {.importc, cdecl.}
proc igPopID*() {.importc, cdecl.}
proc igTextUnformatted*(txt: cstring) {.importc, cdecl.}
proc igSliderFloat*(label: cstring; v: ptr cfloat; vMin, vMax: cfloat): bool {.importc, cdecl.}
proc igDragInt*(label: cstring; v: ptr cint; speed: cfloat): bool {.importc, cdecl.}
proc igCheckbox*(label: cstring; v: ptr bool): bool {.importc, cdecl.}
proc igTreeNodeStr*(label: cstring): bool {.importc, cdecl.}
proc igTreePop*() {.importc, cdecl.}
proc igSeparator*() {.importc, cdecl.}
proc igSameLine*() {.importc, cdecl.}
proc igButton*(label: cstring): bool {.importc, cdecl.}
proc igInputText*(label: cstring; buf: ptr char; bufSize: csize_t): bool {.importc, cdecl.}
proc igWantCaptureMouse*(): bool {.importc, cdecl.}
proc igWantCaptureKeyboard*(): bool {.importc, cdecl.}

# --- Move-Only RAII ImGui Lifecycle Handle ---------------------------------

type
  HudCtx* = object
    active: bool
    headless: bool

proc `=wasMoved`*(x: var HudCtx) =
  x.active = false

proc `=copy`*(dest: var HudCtx; src: HudCtx) {.error.}

proc `=destroy`*(x: HudCtx) =
  if x.active:
    igShutdownSdl3Gpu(x.headless)

proc initHudCtx*(win: nil ptr SDL_Window; dev: ptr SDL_GPUDevice;
                 colorFmt, depthFmt: cint; w, h: uint32; headless: bool): HudCtx =
  result = default(HudCtx)
  if igInitSdl3Gpu(win, dev, colorFmt, depthFmt, cint(w), cint(h), headless):
    result.active = true
    result.headless = headless

# --- Scoped Stack-Safe Templates (impossible to leak Begin/End or Push/Pop) -

template uiWindow*(title: cstring; body: untyped) =
  if igBegin(title):
    try:
      body
    finally:
      igEnd()
  else:
    igEnd()

template uiId*(id: cstring; body: untyped) =
  igPushIDStr(id)
  try:
    body
  finally:
    igPopID()

template uiTree*(label: cstring; body: untyped) =
  if igTreeNodeStr(label):
    try:
      body
    finally:
      igTreePop()

# --- Compile-Time `fieldPairs` Auto-Inspector (overloaded for Nimony 6.0) --

proc inspect*(label: string; x: var float32) =
  var lbl = label
  discard igSliderFloat(toCString(lbl), cast[ptr cfloat](addr x), -100.0'f32, 100.0'f32)

proc inspect*(label: string; x: var int32) =
  var lbl = label
  var tmp = cint(x)
  if igDragInt(toCString(lbl), addr tmp, 0.25'f32):
    x = int32(tmp)

proc inspect*(label: string; x: var int) =
  var lbl = label
  var tmp = cint(x)
  if igDragInt(toCString(lbl), addr tmp, 0.25'f32):
    x = int(tmp)

proc inspect*(label: string; x: var uint32) =
  var line = label & ": " & $x
  igTextUnformatted(toCString(line))

proc inspect*(label: string; x: var bool) =
  var lbl = label
  discard igCheckbox(toCString(lbl), addr x)

proc inspect*[T: object](label: string; x: var T) =
  var lbl = label
  uiId(toCString(lbl)):
    uiTree(toCString(lbl)):
      for name, val in fieldPairs(x):
        inspect(name, val)

proc inspectReadOnly*(label: string; x: float32) =
  var line = label & ": " & $x
  igTextUnformatted(toCString(line))

proc inspectReadOnly*(label: string; x: bool) =
  var line = label & ": " & $x
  igTextUnformatted(toCString(line))

proc inspectReadOnly*[T: object](label: string; x: T) =
  var lbl = label
  uiId(toCString(lbl)):
    uiTree(toCString(lbl)):
      for name, val in fieldPairs(x):
        inspectReadOnly(name, val)
