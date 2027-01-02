# Multiplayer Networking & Room-Code Threat Model

This document defines the exact security boundary, intended deployment model, and non-guarantees of the 2-peer ENet UDP multiplayer transport and `--room:<code>` handshake in `nimony-tank3d-rl`.

**Summary:** The `--room:<code>` flag is a **non-cryptographic room-label and protocol-version filter** for accidental-mismatch avoidance between cooperative, friendly peers. It is **not** an authentication, authorization, encryption, or anti-abuse mechanism. For play over untrusted networks (public Wi-Fi or the open Internet), tunnel UDP traffic through a private VPN such as **WireGuard** or **Tailscale**.

---

## 1. Intended Deployment & Trust Model

| Deployment Scenario | Supported? | Trust Assumption |
| :--- | :---: | :--- |
| **Loopback / local testing** (`127.0.0.1`) | Yes | Single trusted machine |
| **Trusted LAN** (home / studio network) | Yes | All peers with network reachability to the host UDP port are cooperative; `--room` only prevents joining the wrong lobby or mixing incompatible builds |
| **WAN over WireGuard / Tailscale / ZeroTier VPN** | Yes | The VPN layer provides peer identity, encryption, integrity, and access control; ENet + `--room` run inside the authenticated tunnel |
| **Direct port-forwarded WAN / public Internet** | **Not recommended** | Untrusted hosts can sniff, replay, spoof, hijack, or flood the host UDP port regardless of `--room` |

**Who may join:** Any network peer able to reach the host's UDP socket (`ENET_HOST_ANY` / `0.0.0.0:<port>`) and supply the matching 32-bit `roomToken` in its ENet `CONNECT` `data` field before another peer claims the match slot.

---

## 2. Exact Current Implementation

Verified directly against `match_coro.nim`, `tank_client.nim`, `wan_replay.nim`, `client_hud.nim`, and `enet.nim`:

1. **Token derivation (`match_coro.nim:computeRoomToken`):**
   - Computes a deterministic, unkeyed **32-bit FNV-1a** hash initialized with `2166136261'u32 xor NetProtoVersion` (currently `NetProtoVersion = 1'u32`), multiplied by FNV prime `16777619'u32`, then mixed byte-by-byte over the room code string (default `DefaultRoomCode = "public"`). A zero result is remapped to `1'u32`.
   - No cryptographic hash, HMAC, KDF, salt, nonce, or challenge–response is used. The same `(NetProtoVersion, roomCode)` always yields the same 32-bit integer on every run.
2. **Handshake transport (`tank_client.nim:startNetLobby`, `match_coro.nim:runHostLobby` / `runJoinLobby`):**
   - Transport is plain, unencrypted **ENet 1.3.17 over UDP** (`libenet`) with 2 channels:
     - **ENet `CONNECT` header `data` (`uint32`):** Joining peer passes `roomToken` to `enet_host_connect(..., 2'u, roomToken)` in cleartext.
     - **Channel 0 (unreliable):** Rolling history of player inputs (`InputPacket` in `tank_client.nim:sendAndPredictRemote`).
     - **Channel 1 (reliable):** 60-frame `FNV-1a64` `WorldState` desync checksums (`SyncCheckPacket` in `wan_replay.nim`) and post-race rematch votes (`RematchMagic = 0x52454D31` in `match_coro.nim`).
   - **Host check (`runHostLobby`):** Binds `ENET_HOST_ANY` (`0.0.0.0`) with `peerCount = 2` and a 15-second lobby timeout. On `ENET_EVENT_TYPE_CONNECT`, compares `ev.data != expectedToken`. Mismatches are disconnected with `DisconnectBadRoomToken` (`0xBAD00001`) while the host continues waiting; the first matching peer enters the 3-second `npCountdown` and then `npActive`.
   - **Join side (`runJoinLobby`):** Waits up to 10 seconds for `ENET_EVENT_TYPE_CONNECT` and does **not** verify any host identity or token. If disconnected with `DisconnectBadRoomToken`, it surfaces `"Invalid room code or protocol mismatch"`.
3. **Plaintext visibility & logging (`tank_client.nim:startNetLobby`, `client_hud.nim`):**
   - `startNetLobby` logs the room code **verbatim in plaintext to stdout** on both host and client:
     - `ENet HOST listening on UDP port <port> (room='<roomCode>', proto=v1)...`
     - `ENet JOIN connecting to <hostIp>:<port> (room='<roomCode>', proto=v1)...`
   - Passing `--room:<code>` on the CLI exposes the value in shell history and process tables (`ps` / `/proc/<pid>/cmdline`).
   - In the `-d:hud` Dear ImGui menu (`client_hud.nim`), `"Room Code"` is an unmasked plain text input (`array[64, char]`).
   - This behavior is intentional and consistent with the room code being a **non-secret room label**, not a credential. **Never enter real passwords or reusable secrets into `--room` or the HUD Room Code field.**

---

## 3. What the Room Code DOES and DOES NOT Provide

### Provided (Accidental-Mismatch Filter)

- **Accidental cross-room filtering:** Prevents friendly peers on the same LAN/VPN from accidentally connecting to a host running a different `--room:<code>` label.
- **Protocol-version mismatch filtering:** Because `NetProtoVersion` is mixed into `computeRoomToken`, a peer compiled with an incompatible protocol version receives `Invalid room code or protocol mismatch` instead of desyncing mid-race.
- **Clean lobby recovery on mismatch:** A rejected peer does not abort the host's `npWaitingForPeer` lobby; a valid peer can still join within the lobby timeout.

### Explicitly NOT Provided (Security Non-Guarantees)

- **No encryption / confidentiality:** All UDP packets (ENet `CONNECT` `data`, `InputPacket`, `SyncCheckPacket`, `RematchMagic`) travel in cleartext.
- **No cryptographic peer authentication:** A deterministic 32-bit FNV-1a token proves neither peer identity nor possession of a secret. In addition, the joining client performs zero verification of the host.
- **No anti-replay protection:** The 32-bit token is static across sessions. Any passive observer who captures a single `CONNECT` datagram learns the exact `uint32` token and can replay it directly—without even recovering the original room string.
- **No spoofing, tampering, or MITM protection:** An on-path or local attacker can inject/modify UDP packets, spoof inputs, forge `SyncCheckPacket` desync alerts or `RematchMagic` packets, or impersonate the host. Note that the 60-frame `FNV-1a64` `SyncCheckPacket` detects simulation divergence (determinism bugs or drift), not adversarial tampering.
- **No brute-force or DoS protection:** The token space is 32 bits (`uint32`), there is no per-IP rate limiting or backoff, the host binds `0.0.0.0` with `peerCount = 2` and a 15-second timeout, and any unauthenticated host can consume the peer slots or flood the UDP port.
- **No local secrecy:** Room codes are printed to stdout by `startNetLobby`, visible in CLI arguments, and unmasked in the HUD.

---

## 4. What `make client-net-auth-test` Proves (and Does Not Prove)

The Makefile target `make client-net-auth-test` is retained under its existing name for CI/workflow continuity. Its actual scope is strictly **functional mismatch filtering**, not security testing:

| Property | Tested by `make client-net-auth-test`? | Details |
| :--- | :---: | :--- |
| Mismatched `--room` rejected cleanly at `frame=0` | **Yes** | Verifies `--room:wrongcode` triggers `"Invalid room code or protocol mismatch"` and host `"rejected peer"` without advancing simulation frames |
| Host lobby remains available after mismatch | **Yes** | Verifies a subsequent `--room:secret42` peer connects and finishes with identical `FNV1a64` world-state hash |
| Cryptographic authentication, secrecy, anti-replay, anti-spoofing, brute-force resistance, or DoS resilience | **No** | None of these properties exist in the protocol or are tested |

---

## 5. Practical Deployment Guidance

1. **LAN play:** Run `--host <port> --room:<label>` and `--join <lan-ip> <port> --room:<label>` on a trusted local network. Use a short, non-sensitive room label (e.g. `mud2026`).
2. **Internet / WAN play:** Connect both machines over **WireGuard**, **Tailscale**, or another authenticated, encrypted overlay VPN, and pass the host's VPN IP to `--join <vpn-ip> <port>`. Rely on the VPN firewall/ACL to restrict who can reach the UDP port.
3. **Avoid direct public port-forwarding:** Do not port-forward the host's ENet UDP port to the public Internet expecting `--room` to keep strangers out or protect match traffic.

---

## 6. Out of Scope / Future Authenticated Sessions

Per the project's scope, `match_coro.nim`'s `NetPhase`/`NetSession` sum type, ENet interface, and existing room-code interoperability are kept unchanged—no custom cryptography is implemented here. If standalone authenticated/encrypted WAN sessions without a VPN are ever required in the future, they should be designed separately against a reviewed, established cryptographic transport or handshake library (for example, DTLS or a Noise-based UDP wrapper / established authenticated relay) with its own explicit threat model, key-management story, and DoS/rate-limiting design.
