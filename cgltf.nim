# Thin Strict Non-Nil Binding to `cgltf.h` (via `third_party/cgltf_shim.c`)
# Loads named articulated glTF 2.0 nodes ("Hull", "Turret", "Barrel") into
# flat 9-float interleaved vertex arrays matching tank_client.nim's meshPipe.

{.passL: "-lgltf_tank".}

proc tank_gltf_load_node(path, nodeName: cstring;
                         tintR, tintG, tintB: float32;
                         outVerts: ptr (nil ptr float32);
                         outVertCount: ptr uint32): cint {.importc, cdecl.}

proc tank_gltf_free_verts(verts: ptr float32) {.importc, cdecl.}

proc loadGltfNodeVerts*(path, nodeName: string;
                        tintR, tintG, tintB: float32;
                        outVerts: var seq[float32]): bool =
  ## Loads a named glTF 2.0 node from `.glb`/`.gltf` into interleaved
  ## `[px, py, pz, nx, ny, nz, r, g, b]` floats. Returns false on missing file/node.
  result = false
  outVerts = @[]
  var p = path
  var n = nodeName
  var rawPtr: nil ptr float32 = nil
  var vertCount: uint32 = 0'u32
  let ok = tank_gltf_load_node(toCString(p), toCString(n), tintR, tintG, tintB,
                               addr rawPtr, addr vertCount)
  let nonNil = rawPtr
  if ok == 0 or nonNil == nil or vertCount == 0'u32:
    if nonNil != nil: tank_gltf_free_verts(nonNil)
    return
  let floats = int(vertCount) * 9
  outVerts = newSeq[float32](floats)
  let src = cast[ptr UncheckedArray[float32]](nonNil)
  for i in 0 ..< floats:
    outVerts[i] = src[i]
  tank_gltf_free_verts(nonNil)
  result = true
