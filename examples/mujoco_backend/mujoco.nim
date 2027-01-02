## Minimal pure-importc Nimony wrapper for MuJoCo 4.2.0 C API (0 lines of C shim).
## Strict non-nil pointers (zero `lenientnils`): fallible C constructors return `nil ptr T`.
{.passC: "-ffp-contract=off".}

const
  mujocoRoot {.strdefine.}: string = "mujoco-4.2.0"
  mjHeader = "<mujoco/mujoco.h>"

{.passC: "-I" & mujocoRoot & "/include".}
{.passL: "-L" & mujocoRoot & "/lib -Wl,-rpath," & mujocoRoot & "/lib -lmujoco".}

const
  mjOBJ_BODY* = 1.cint
  mjOBJ_GEOM* = 5.cint
  mjOBJ_HFIELD* = 9.cint

  mjSTATE_TIME*         = (1 shl 0).cint
  mjSTATE_QPOS*         = (1 shl 1).cint
  mjSTATE_QVEL*         = (1 shl 2).cint
  mjSTATE_ACT*          = (1 shl 3).cint
  mjSTATE_HISTORY*      = (1 shl 4).cint
  mjSTATE_WARMSTART*    = (1 shl 5).cint
  mjSTATE_CTRL*         = (1 shl 6).cint
  mjSTATE_QFRC_APPLIED* = (1 shl 7).cint
  mjSTATE_XFRC_APPLIED* = (1 shl 8).cint
  mjSTATE_EQ_ACTIVE*    = (1 shl 9).cint
  mjSTATE_MOCAP_POS*    = (1 shl 10).cint
  mjSTATE_MOCAP_QUAT*   = (1 shl 11).cint
  mjSTATE_USERDATA*     = (1 shl 12).cint
  mjSTATE_PLUGIN*       = (1 shl 13).cint
  mjSTATE_PLASTIC*      = (1 shl 14).cint

  mjSTATE_PHYSICS*     = mjSTATE_QPOS or mjSTATE_QVEL or mjSTATE_ACT or mjSTATE_HISTORY or mjSTATE_PLASTIC
  mjSTATE_FULLPHYSICS* = mjSTATE_TIME or mjSTATE_PHYSICS or mjSTATE_PLUGIN
  mjSTATE_USER*        = mjSTATE_CTRL or mjSTATE_QFRC_APPLIED or mjSTATE_XFRC_APPLIED or
                         mjSTATE_EQ_ACTIVE or mjSTATE_MOCAP_POS or mjSTATE_MOCAP_QUAT or mjSTATE_USERDATA
  mjSTATE_INTEGRATION* = mjSTATE_FULLPHYSICS or mjSTATE_USER or mjSTATE_WARMSTART

type
  mjtNum* = cdouble
  mjtSize* = int64

  mjModel* {.importc: "mjModel", header: mjHeader.} = object
    nq*: mjtSize
    nv*: mjtSize
    nu*: mjtSize
    nbody*: mjtSize
    nhfield*: mjtSize
    nhfielddata*: mjtSize
    narena*: mjtSize
    nbuffer*: mjtSize
    hfield_size*: ptr UncheckedArray[mjtNum]
    hfield_nrow*: ptr UncheckedArray[cint]
    hfield_ncol*: ptr UncheckedArray[cint]
    hfield_adr*: ptr UncheckedArray[cint]
    hfield_data*: ptr UncheckedArray[cfloat]

  mjData* {.importc: "mjData", header: mjHeader.} = object
    narena*: mjtSize
    nbuffer*: mjtSize
    parena*: csize_t
    maxuse_stack*: mjtSize
    maxuse_arena*: mjtSize
    ncon*: cint
    nefc*: cint
    time*: mjtNum
    qpos*: ptr UncheckedArray[mjtNum]
    qvel*: ptr UncheckedArray[mjtNum]
    qacc_warmstart*: ptr UncheckedArray[mjtNum]
    ctrl*: ptr UncheckedArray[mjtNum]
    xpos*: ptr UncheckedArray[mjtNum]
    cfrc_ext*: ptr UncheckedArray[mjtNum]

proc mj_version*(): cint {.importc, header: mjHeader.}
proc mj_versionString*(): cstring {.importc, header: mjHeader.}
proc mj_loadXML*(filename: cstring; vfs: nil pointer; error: cstring; error_sz: cint): nil ptr mjModel {.importc, header: mjHeader.}
proc mj_copyModel*(dest: nil ptr mjModel; src: ptr mjModel): nil ptr mjModel {.importc, header: mjHeader.}
proc mj_deleteModel*(m: ptr mjModel) {.importc, header: mjHeader.}
proc mj_sizeModel*(m: ptr mjModel): mjtSize {.importc, header: mjHeader.}
proc mj_makeData*(m: ptr mjModel): nil ptr mjData {.importc, header: mjHeader.}
proc mj_copyData*(dest: ptr mjData; m: ptr mjModel; src: ptr mjData): nil ptr mjData {.importc, header: mjHeader.}
proc mj_resetData*(m: ptr mjModel; d: ptr mjData) {.importc, header: mjHeader.}
proc mj_deleteData*(d: ptr mjData) {.importc, header: mjHeader.}
proc mj_step*(m: ptr mjModel; d: ptr mjData) {.importc, header: mjHeader.}
proc mj_forward*(m: ptr mjModel; d: ptr mjData) {.importc, header: mjHeader.}
proc mj_rnePostConstraint*(m: ptr mjModel; d: ptr mjData) {.importc, header: mjHeader.}
proc mj_name2id*(m: ptr mjModel; objType: cint; name: cstring): cint {.importc, header: mjHeader.}
proc mj_stateSize*(m: ptr mjModel; sig: cint): cint {.importc, header: mjHeader.}
proc mj_getState*(m: ptr mjModel; d: ptr mjData; state: ptr mjtNum; sig: cint) {.importc, header: mjHeader.}
proc mj_setState*(m: ptr mjModel; d: ptr mjData; state: ptr mjtNum; sig: cint) {.importc, header: mjHeader.}
