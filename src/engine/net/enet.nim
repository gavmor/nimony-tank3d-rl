# Minimal pure-Nimony importc binding to libenet 1.3.17 (/usr/include/enet/enet.h)
when defined(windows):
  {.passL: "-lenet -lws2_32 -lwinmm".}
else:
  {.passL: "-lenet".}

const
  ENET_HOST_ANY* = 0'u32
  ENET_PACKET_FLAG_RELIABLE* = 1'u32
  ENET_PACKET_FLAG_UNSEQUENCED* = 2'u32

  ENET_EVENT_TYPE_NONE* = 0'i32
  ENET_EVENT_TYPE_CONNECT* = 1'i32
  ENET_EVENT_TYPE_DISCONNECT* = 2'i32
  ENET_EVENT_TYPE_RECEIVE* = 3'i32

type
  ENetAddress* {.importc: "ENetAddress", header: "<enet/enet.h>", bycopy.} = object
    host*: uint32
    port*: uint16

  ENetPacket* {.importc: "ENetPacket", header: "<enet/enet.h>", bycopy.} = object
    referenceCount*: uint
    flags*: uint32
    data*: nil ptr UncheckedArray[uint8]
    dataLength*: uint
    freeCallback*: pointer
    userData*: pointer

  ENetPeer* {.importc: "ENetPeer", header: "<enet/enet.h>", incompleteStruct.} = object

  ENetEvent* {.importc: "ENetEvent", header: "<enet/enet.h>", bycopy.} = object
    `type`*: cint
    peer*: nil ptr ENetPeer
    channelID*: uint8
    data*: uint32
    packet*: nil ptr ENetPacket

when defined(nimNativeBackend):
  type
    ENetHost* {.importc: "ENetHost", header: "<enet/enet.h>", incompleteStruct.} = object
else:
  type
    ENetHost* {.importc: "ENetHost", header: "<enet/enet.h>", incompleteStruct.} = object
      totalSentData*: uint32
      totalSentPackets*: uint32
      totalReceivedData*: uint32
      totalReceivedPackets*: uint32

proc enet_initialize*(): cint {.importc, header: "<enet/enet.h>".}
proc enet_deinitialize*() {.importc, header: "<enet/enet.h>".}
proc enet_linked_version*(): uint32 {.importc, header: "<enet/enet.h>".}
proc enet_address_set_host*(address: ptr ENetAddress; hostName: cstring): cint {.importc, header: "<enet/enet.h>".}
proc enet_host_create*(address: nil ptr ENetAddress; peerCount, channelLimit: uint;
                       incomingBandwidth, outgoingBandwidth: uint32): nil ptr ENetHost {.importc, header: "<enet/enet.h>".}
proc enet_host_destroy*(host: ptr ENetHost) {.importc, header: "<enet/enet.h>".}
proc enet_host_connect*(host: ptr ENetHost; address: ptr ENetAddress;
                        channelCount: uint; data: uint32): nil ptr ENetPeer {.importc, header: "<enet/enet.h>".}
proc enet_host_service*(host: ptr ENetHost; event: ptr ENetEvent;
                        timeout: uint32): cint {.importc, header: "<enet/enet.h>".}
proc enet_host_flush*(host: ptr ENetHost) {.importc, header: "<enet/enet.h>".}
proc enet_packet_create*(data: pointer; dataLength: uint;
                         flags: uint32): nil ptr ENetPacket {.importc, header: "<enet/enet.h>".}
proc enet_packet_destroy*(packet: ptr ENetPacket) {.importc, header: "<enet/enet.h>".}
proc enet_peer_send*(peer: ptr ENetPeer; channelID: uint8;
                     packet: ptr ENetPacket): cint {.importc, header: "<enet/enet.h>".}
proc enet_peer_disconnect*(peer: ptr ENetPeer; data: uint32) {.importc, header: "<enet/enet.h>".}
proc enet_peer_disconnect_now*(peer: ptr ENetPeer; data: uint32) {.importc, header: "<enet/enet.h>".}
proc enet_peer_reset*(peer: ptr ENetPeer) {.importc, header: "<enet/enet.h>".}

proc enetHostSentBytes*(host: ptr ENetHost): uint32 {.inline.} =
  when defined(nimNativeBackend):
    0'u32
  else:
    host.totalSentData

proc enetHostSentPackets*(host: ptr ENetHost): uint32 {.inline.} =
  when defined(nimNativeBackend):
    0'u32
  else:
    host.totalSentPackets

proc enetHostRecvBytes*(host: ptr ENetHost): uint32 {.inline.} =
  when defined(nimNativeBackend):
    0'u32
  else:
    host.totalReceivedData

proc enetHostRecvPackets*(host: ptr ENetHost): uint32 {.inline.} =
  when defined(nimNativeBackend):
    0'u32
  else:
    host.totalReceivedPackets
