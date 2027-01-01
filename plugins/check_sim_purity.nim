# Nimony 6.0.0 NIF Compiler Plugin: Deterministic Headless Sim Purity Verifier
#
# Dual-mode plugin:
#   1. Module plugin:   {.plugin: "plugins/check_sim_purity".}
#      Attached at top of tank3d_core.nim, terrain_config.nim, client_sim.nim.
#      Enforces at compile time across the entire module:
#        - Rule 1: Transitive multi-hop POD struct validator via `needTypes` /
#                  `loadTypeDefinitions()` (forbids ref, ptr, owned, cstring,
#                  pointer, proc/closure, seq, string, openArray across local &
#                  foreign nested structs, arrays, tuples, distincts, variants)
#        - Rule 2: Import / symbol-origin allowlist (project foreign modules
#                  resolved via loadForeignModule + filePath, and stdlib prefixes)
#        - Rule 3: Forbidden call banlist (heap alloc, RNG, clocks, JSON, IO, GPU)
#   2. Template plugin: template deterministicSim*(body: typed) {.plugin: "plugins/check_sim_purity".}
#      Guards individual simulation blocks with Rule 3.

import plugins
import std / [cmdline, strutils]

const
  AllowedProjectFiles = [
    "tank3d_core.nim",
    "terrain_config.nim",
    "client_sim.nim"
  ]

  AllowedStdlibPrefixes = [
    "sys", "mat", "com", "exp", "fre", "hyp", "pow", "rou", "spe", "tri", "typ"
  ]

  ForbiddenTypeNames = ["seq", "string", "cstring", "openArray"]

  BuiltinPodTypes = [
    "int", "int8", "int16", "int32", "int64",
    "uint", "uint8", "uint16", "uint32", "uint64",
    "float", "float32", "float64", "bool", "char", "byte",
    "Natural", "Positive", "BiggestInt", "BiggestFloat",
    "cint", "cuint", "cfloat", "cdouble", "csize_t"
  ]

  ForbiddenCalls = [
    "alloc", "alloc0", "allocShared", "allocShared0", "realloc",
    "new", "newSeq", "newSeqOfCap", "setLen", "newString", "newStringOfCap",
    "rand", "randomize", "initRand", "SDL_GetTicks", "epochTime", "getTime",
    "toJson", "fromJson", "parseJson", "readFile", "writeFile", "open",
    "SDL_AcquireGPUCommandBuffer", "SDL_UploadToGPUTexture", "SDL_BeginGPURenderPass",
    "igNewFrame", "igPrepareDrawData", "ma_shim_voice_start",
    "echo", "write", "writeLine"
  ]

type
  Violation = object
    info: LineInfo
    msg: string

  TypeEntry = object
    sym: SymId
    body: NifCursor
    isTypevar: bool

  ModCheckCache = object
    selfMod: string
    checkedMods: seq[string]
    badMods: seq[string]
    badPaths: seq[string]

  CheckCtx = object
    knownTypes: seq[TypeEntry]
    missing: seq[SymId]
    visiting: seq[SymId]
    cache: ModCheckCache
    errs: seq[Violation]

proc inList(name: string; list: openArray[string]): bool =
  for item in list:
    if name == item:
      return true
  result = false

proc addViolation(ctx: var CheckCtx; info: LineInfo; msg: string) =
  ctx.errs.add(Violation(info: info, msg: msg))

proc findKnownType(ctx: CheckCtx; sym: SymId; entryOut: var TypeEntry): bool =
  for i in 0 ..< ctx.knownTypes.len:
    if ctx.knownTypes[i].sym == sym:
      entryOut = ctx.knownTypes[i]
      return true
  result = false

proc addMissing(ctx: var CheckCtx; sym: SymId) =
  for s in ctx.missing:
    if s == sym: return
  ctx.missing.add(sym)

proc isVisiting(ctx: CheckCtx; sym: SymId): bool =
  for s in ctx.visiting:
    if s == sym: return true
  result = false

# --- Step 1: Index Local + Compiler-Supplied Type Declarations -------------

proc collectTypeDecls(n: NifCursor; dst: var seq[TypeEntry]) =
  if n.kind != TagLit: return
  if n.stmtKind == TypeS:
    let td = asTypeDecl(n)
    if td.name.kind in {Symbol, SymbolDef}:
      dst.add(TypeEntry(sym: td.name.symId, body: td.body, isTypevar: false))
    return
  if isTypevarDecl(n):
    let tv = firstChild(n)
    if tv.kind in {Symbol, SymbolDef}:
      dst.add(TypeEntry(sym: tv.symId, body: default(NifCursor), isTypevar: true))
    return
  for ch in n.children:
    collectTypeDecls(ch, dst)

# --- Step 2: Transitive Multi-Hop POD Field Validator ----------------------

proc checkPodType(ctx: var CheckCtx; t: NifCursor; structName, fieldPath: string)

proc joinPath(prefix, name: string): string {.inline.} =
  if prefix.len == 0: name else: prefix & "." & name

proc checkObjectFields(ctx: var CheckCtx; objNode: NifCursor; structName, prefix: string;
                       skipFirst: bool = true) =
  var first = skipFirst
  for ch in objNode.children:
    if first:
      first = false
      continue
    if ch.kind == TagLit and ch.otherKind in {FldU, GfldU}:
      let loc = asLocal(ch)
      ctx.checkPodType(loc.typ, structName, joinPath(prefix, symBasename(loc.name.symId)))
    elif ch.kind == TagLit and (ch.stmtKind in {CaseS, StmtsS} or ch.otherKind in {OfU, ElseU}):
      ctx.checkObjectFields(ch, structName, prefix, skipFirst = false)

proc checkTupleFields(ctx: var CheckCtx; tupNode: NifCursor; structName, fieldPath: string) =
  var idx = 0
  for ch in tupNode.children:
    if ch.kind == TagLit and ch.otherKind == KvU:
      var c = firstChild(ch)
      let fname = if c.kind in {Ident, Symbol, SymbolDef}:
                    if c.kind == Ident: identText(c) else: symBasename(c.symId)
                  else: $idx
      skip c
      if c.hasMore:
        ctx.checkPodType(c, structName, joinPath(fieldPath, fname))
    elif ch.kind == TagLit and ch.otherKind in {FldU, GfldU}:
      let loc = asLocal(ch)
      ctx.checkPodType(loc.typ, structName, joinPath(fieldPath, symBasename(loc.name.symId)))
    else:
      ctx.checkPodType(ch, structName, fieldPath & "[" & $idx & "]")
    idx += 1

proc checkPodSymbol(ctx: var CheckCtx; t: NifCursor; structName, fieldPath: string) =
  let sym = t.symId
  let base = symBasename(sym)
  if inList(base, ForbiddenTypeNames):
    ctx.addViolation(t.info, "sim purity: field '" & structName & "." & fieldPath &
      "' uses forbidden non-POD type '" & base & "'")
    return
  if inList(base, BuiltinPodTypes):
    return
  var entry = default(TypeEntry)
  if ctx.findKnownType(sym, entry):
    if not entry.isTypevar and not ctx.isVisiting(sym):
      ctx.visiting.add(sym)
      ctx.checkPodType(entry.body, structName, fieldPath)
      discard ctx.visiting.pop()
  else:
    ctx.addMissing(sym)

proc checkPodTag(ctx: var CheckCtx; t: NifCursor; structName, fieldPath: string) =
  let label = "sim purity: field '" & structName & "." & fieldPath & "' "
  case t.typeKind
  of RefT, OwnedT:
    ctx.addViolation(t.info, label & "forbids 'ref'")
  of PtrT:
    ctx.addViolation(t.info, label & "forbids 'ptr'")
  of CstringT:
    ctx.addViolation(t.info, label & "forbids 'cstring'")
  of PointerT:
    ctx.addViolation(t.info, label & "forbids 'pointer'")
  of ProctypeT, ClosureTupleT, ItertypeT:
    ctx.addViolation(t.info, label & "forbids proc/closure in POD state")
  of IT, UT, FT, CT, BoolT, VoidT, EnumT, OnumT, AnumT, SetT, RangetypeT, ConceptT:
    discard
  of ArrayT:
    for ch in t.children:
      ctx.checkPodType(ch, structName, fieldPath & "[]")
      break
  of DistinctT:
    for ch in t.children:
      ctx.checkPodType(ch, structName, fieldPath)
      break
  of ObjectT:
    ctx.checkObjectFields(t, structName, fieldPath, skipFirst = true)
  of TupleT:
    ctx.checkTupleFields(t, structName, fieldPath)
  else:
    for ch in t.children:
      ctx.checkPodType(ch, structName, fieldPath)

proc checkPodType(ctx: var CheckCtx; t: NifCursor; structName, fieldPath: string) =
  if t.kind == Symbol:
    ctx.checkPodSymbol(t, structName, fieldPath)
  elif t.kind == TagLit:
    ctx.checkPodTag(t, structName, fieldPath)

proc checkLocalStructs(ctx: var CheckCtx; n: NifCursor) =
  if n.kind != TagLit: return
  if n.stmtKind == TypeS:
    let td = asTypeDecl(n)
    if td.name.kind in {Symbol, SymbolDef} and not isGeneric(td):
      let structName = symBasename(td.name.symId)
      ctx.visiting.add(td.name.symId)
      ctx.checkPodType(td.body, structName, "")
      discard ctx.visiting.pop()
    return
  for ch in n.children:
    ctx.checkLocalStructs(ch)

# --- Step 3: Import Allowlist & Call/Symbol Purity Walk --------------------

proc isAllowedProjectPath(path: string): bool =
  let norm = path.replace('\\', '/')
  for allowed in AllowedProjectFiles:
    if norm == allowed or norm.endsWith("/" & allowed):
      return true
  result = false

proc isAllowedStdlibSuffix(modSuffix: string): bool =
  for pfx in AllowedStdlibPrefixes:
    if modSuffix.startsWith(pfx):
      return true
  result = false

proc findSelfModule(root: NifCursor): string =
  if root.kind == SymbolDef:
    let m = symModule(root.symId)
    if m.len > 0: return m
  elif root.kind == TagLit:
    for ch in root.children:
      let m = findSelfModule(ch)
      if m.len > 0: return m
  result = ""

proc findBadModReason(cache: ModCheckCache; modSuffix: string): string =
  for i in 0 ..< cache.badMods.len:
    if cache.badMods[i] == modSuffix:
      return cache.badPaths[i]
  result = ""

proc checkSymbolOrigin(ctx: var CheckCtx; sym: SymId; info: LineInfo) =
  let m = symModule(sym)
  if m.len == 0 or m == ctx.cache.selfMod:
    return
  if inList(m, ctx.cache.checkedMods):
    let reason = findBadModReason(ctx.cache, m)
    if reason.len > 0:
      ctx.addViolation(info, "sim purity: symbol '" & symBasename(sym) &
        "' pulls from non-allowlisted module '" & reason & "'")
    return
  ctx.cache.checkedMods.add(m)
  let fm = loadForeignModule(m)
  if fm.found:
    let decl = fm.findDecl(sym)
    let fp = if decl.hasMore: filePath(decl.info) else: m
    if not isAllowedProjectPath(fp):
      ctx.cache.badMods.add(m)
      ctx.cache.badPaths.add(fp)
      ctx.addViolation(info, "sim purity: symbol '" & symBasename(sym) &
        "' pulls from non-allowlisted module '" & fp & "'")
  elif not isAllowedStdlibSuffix(m):
    ctx.cache.badMods.add(m)
    ctx.cache.badPaths.add(m)
    ctx.addViolation(info, "sim purity: symbol '" & symBasename(sym) &
      "' pulls from non-allowlisted stdlib suffix '" & m & "'")

proc checkCallNode(ctx: var CheckCtx; n: NifCursor) =
  let call = asCall(n)
  if call.fn.kind == Symbol:
    let fnName = symBasename(call.fn.symId)
    if inList(fnName, ForbiddenCalls):
      ctx.addViolation(n.info, "sim purity: forbidden call '" & fnName & "'")

proc walkPurity(ctx: var CheckCtx; n: NifCursor) =
  if n.kind == Symbol:
    ctx.checkSymbolOrigin(n.symId, n.info)
  elif n.kind == TagLit:
    if n.stmtKind == CommentS:
      return
    if n.stmtKind == CallS or n.exprKind == CallX:
      ctx.checkCallNode(n)
    for ch in n.children:
      ctx.walkPurity(ch)

proc scanBlock(n: NifCursor): NifBuilder =
  if n.kind == TagLit and (n.exprKind == CallX or n.stmtKind == CallS):
    let call = asCall(n)
    if call.fn.kind == Symbol:
      let bn = symBasename(call.fn.symId)
      if inList(bn, ForbiddenCalls):
        return errorTree("deterministicSim violation: forbidden call '" & bn & "' inside headless simulation", n)
  if n.kind == TagLit:
    for ch in n.children:
      let err = scanBlock(ch)
      if not err.isEmpty:
        return err
  result = createTree()

# --- Main Plugin Entrypoint (Multi-Round needTypes Exchange) ---------------

proc transformModule(root, extDefs: NifCursor): NifBuilder =
  var ctx = CheckCtx(
    knownTypes: @[], missing: @[], visiting: @[],
    cache: ModCheckCache(selfMod: findSelfModule(root), checkedMods: @[], badMods: @[], badPaths: @[]),
    errs: @[]
  )
  collectTypeDecls(root, ctx.knownTypes)
  collectTypeDecls(extDefs, ctx.knownTypes)
  ctx.checkLocalStructs(root)

  if ctx.missing.len > 0:
    return needTypes(ctx.missing)

  ctx.walkPurity(root)

  result = createTree()
  var r = root
  if ctx.errs.len == 0:
    result.takeTree(r)
    return

  result.withTree StmtsS, root.info:
    for i in 0 ..< ctx.errs.len:
      result.addTree(errorTree(ctx.errs[i].msg, ctx.errs[i].info))
    if root.kind == TagLit and root.stmtKind == StmtsS:
      var body = firstChild(root)
      while body.hasMore:
        result.takeTree(body)
    else:
      result.takeTree(r)

proc transform(input: NifCursor): NifBuilder =
  if pluginName(input).len > 0:
    var body = callArgs(input)
    let err = scanBlock(body)
    if not err.isEmpty:
      return err
    result = createTree()
    result.takeTree(body)
  else:
    let extDefs = if paramCount() >= 3: loadTypeDefinitions() else: default(NifCursor)
    result = transformModule(input, extDefs)

saveTree transform(loadPluginInput())
