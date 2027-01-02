# Thin Strict Non-Nil Binding to `cgltf.h` (via `third_party/cgltf_shim.c`)
# Loads named articulated glTF 2.0 nodes ("Hull", "Turret", "Barrel") into
# flat 9-float interleaved vertex arrays matching tank_client.nim's meshPipe.

{.passL: "-lgltf_tank".}

type
  GltfLoadStatus* = enum
    gltfOk = 0
    gltfErrArgs = 1
    gltfErrParse = 2
    gltfErrBuffers = 3
    gltfErrValidate = 4
    gltfErrNodeNotFound = 5
    gltfErrUnsupportedPrimitive = 6
    gltfErrInvalidAttribute = 7
    gltfErrInvalidIndices = 8
    gltfErrOverflow = 9
    gltfErrAlloc = 10
    gltfErrEmpty = 11

proc tank_gltf_load_node_status(path, nodeName: cstring;
                                tintR, tintG, tintB: float32;
                                outVerts: ptr (nil ptr float32);
                                outVertCount: ptr uint32): cint {.importc, cdecl.}

proc tank_gltf_status_name(status: cint): cstring {.importc, cdecl.}
proc tank_gltf_free_verts(verts: ptr float32) {.importc, cdecl.}

proc toGltfStatus(code: cint): GltfLoadStatus =
  if code >= 0'i32 and code <= cint(ord(high(GltfLoadStatus))):
    result = GltfLoadStatus(code)
  else:
    result = gltfErrValidate

proc gltfStatusName*(status: GltfLoadStatus): cstring =
  result = tank_gltf_status_name(cint(ord(status)))

proc loadGltfNodeVertsStatus*(path, nodeName: string;
                              tintR, tintG, tintB: float32;
                              outVerts: var seq[float32]): GltfLoadStatus =
  ## Loads a named glTF 2.0 node from `.glb`/`.gltf` into interleaved
  ## `[px, py, pz, nx, ny, nz, r, g, b]` floats, returning a distinct status code.
  outVerts = @[]
  var p = path
  var n = nodeName
  var rawPtr: nil ptr float32 = nil
  var vertCount: uint32 = 0'u32
  let code = tank_gltf_load_node_status(toCString(p), toCString(n), tintR, tintG, tintB,
                                        addr rawPtr, addr vertCount)
  let nonNil = rawPtr
  if code != 0'i32 or nonNil == nil or vertCount == 0'u32:
    if nonNil != nil: tank_gltf_free_verts(nonNil)
    return if code != 0'i32: toGltfStatus(code) else: gltfErrEmpty
  let floats = int(vertCount) * 9
  outVerts = newSeq[float32](floats)
  let src = cast[ptr UncheckedArray[float32]](nonNil)
  for i in 0 ..< floats:
    outVerts[i] = src[i]
  tank_gltf_free_verts(nonNil)
  result = gltfOk

proc loadGltfNodeVerts*(path, nodeName: string;
                        tintR, tintG, tintB: float32;
                        outVerts: var seq[float32]): bool =
  ## Loads a named glTF 2.0 node from `.glb`/`.gltf` into interleaved
  ## `[px, py, pz, nx, ny, nz, r, g, b]` floats. Returns false on any error.
  result = loadGltfNodeVertsStatus(path, nodeName, tintR, tintG, tintB, outVerts) == gltfOk
