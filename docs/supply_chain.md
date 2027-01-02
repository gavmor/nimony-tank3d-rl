# Build Input Supply Chain Integrity & Trust Boundary

This document defines the SHA-256 verification mechanism, digest provenance, trust boundary, CI cache-invalidation policy, and update procedure for directly downloaded build inputs (Issue #24), together with the local prefix completeness/version checks (#105) and host prerequisite preflight (#106).

---

## 1. Pinned Direct Downloads & Digest Provenance

All directly downloaded archives and single-header libraries are pinned in [`scripts/trusted_digests.sha256`](../scripts/trusted_digests.sha256) and verified by [`scripts/verify_sha256.sh`](../scripts/verify_sha256.sh) **before extraction, copy, or compilation**.

| Logical Artifact | Consumer | Upstream Tag & Commit | Provenance Source | SHA-256 |
| :--- | :--- | :--- | :--- | :--- |
| `SDL3-3.4.22.tar.gz` | `scripts/build_deps.sh` | `libsdl-org/SDL` `release-3.4.22` (`4efb4a0d95e8187a77f2574d197e6843e483c5bf`) | GitHub Release API asset `digest` + verified download (15,668,511 B); upstream `.sig` PGP signature also published | `60311d7eb782ba4db8dcf29c01c25e04071973a464a31dd96016dcdbe3ec9427` |
| `imgui-v1.93.1.tar.gz` | `scripts/build_deps.sh` | `ocornut/imgui` `v1.93.1` (`1ddd7ee13d12cf2663ca175141e38398fab39711`) | Repository-pinned tag archive (2,204,434 B); upstream publishes no release checksum file | `ab054563b427b32d3096a1bd975813d355aaabecfeb537f13cfda9d1dedfe2af` |
| `miniaudio-0.11.26.h` | `scripts/build_deps.sh` | `mackron/miniaudio` `0.11.26` (`877ea4a7c2601c7b0f2a44e83dfac42e6470fea6`) | Repository-pinned raw tag blob (4,161,918 B); matches commit tree blob | `6b376c7fbb1352ba1e0e432ab66069b335ea9405e45cb6c30b97ef0f3c9c3e0e` |
| `cgltf-v1.15.h` | `scripts/build_deps.sh` | `jkuhlmann/cgltf` `v1.15` (tag `bbeb5b0b…` → commit `360db1a95480fe102ae9c69b27c5d101167ff5ba`) | Repository-pinned raw tag blob (202,865 B); matches commit tree blob | `e378a21c084bf1f288bb799de827bb26906efb024255f1ecf1705ea13f11c6ec` |
| `enet-1.3.18.tar.gz` | `scripts/build_deps.sh` (Windows MSYS2) | `lsalzman/enet` `v1.3.18` (`2662c0de09e36f2a2030ccc2c528a3e4c9e8138a`) | Repository-pinned tag archive (82,923 B); upstream publishes no release checksum file | `28603c895f9ed24a846478180ee72c7376b39b4bb1287b73877e5eae7d96b0dd` |
| `nimony-6.0.0-a02d1c5c4-linux_amd64.tar.xz` | `.github/workflows/ci-release.yml` | `nim-lang/nimony-website` `nightly-6.0.0-a02d1c5c4` (published `2026-12-29T22:20:41Z`) | GitHub Release API asset `digest` + verified download (13,033,712 B) | `54180bbbdec7d29586d9d17183ab3110bb0edf5b57b804f70f4923679da0e33a` |
| `nimony-6.0.0-a02d1c5c4-macos_arm64.tar.xz` | `.github/workflows/ci-release.yml` | `nim-lang/nimony-website` `nightly-6.0.0-a02d1c5c4` (published `2026-12-29T22:20:41Z`) | GitHub Release API asset `digest` + verified download (9,673,592 B) | `08e64da75fade440039fde60fe0bb4b3046e095478db871d307567ea5fed093f` |
| `nimony-6.0.0-a02d1c5c4-windows_amd64.zip` | `.github/workflows/ci-release.yml` | `nim-lang/nimony-website` `nightly-6.0.0-a02d1c5c4` (published `2026-12-29T22:20:41Z`) | GitHub Release API asset `digest` + verified download (19,733,768 B) | `0243d536dea8bddb9123d560fb29019bc9e7d8bcfbea79c76061b59fb7f17c08` |

> **Note on PR #20 (ImPlot):** PR #20 was still open when this manifest was created. If/when ImPlot is merged into `scripts/build_deps.sh`, its pinned archive digest must be added to `scripts/trusted_digests.sha256` and verified through `download_and_verify` in the same PR.

> **Note on GitHub tag archives:** GitHub's `/archive/refs/tags/*.tar.gz` tarballs (`imgui`, `enet`) are generated on demand from Git trees. If an upstream archive hash ever changes unexpectedly without a tag change, verify the extracted source tree directly against the recorded Git commit SHA before considering a digest refresh.

---

## 2. Verification Mechanics & Platform Support

- [`scripts/verify_sha256.sh`](../scripts/verify_sha256.sh) is a standalone POSIX shell script supporting:
  1. `sha256sum` (Linux, Windows MSYS2 UCRT64)
  2. `shasum -a 256` (macOS)
  3. `openssl dgst -sha256` (cross-platform fallback)
- `scripts/build_deps.sh` downloads every input to a temporary file (`<dest>.download.<pid>`) and invokes `scripts/verify_sha256.sh --rm-on-fail <artifact-name> <temp-file>`.
- On mismatch or missing manifest entry, the temporary file is **deleted immediately** and the build exits non-zero before any `tar` extraction, file copy, or compiler invocation.
- **What this guarantees (and does not guarantee):** SHA-256 verification proves byte-for-byte integrity relative to the repository's reviewed digest manifest (and GitHub Release API asset metadata at review time). A hash pin alone is not independent proof of publisher cryptographic identity unless combined with out-of-band signature verification (such as SDL3's upstream `.sig` PGP signature during version-bump review).

---

## 3. Trust Boundary

### Covered by `scripts/verify_sha256.sh`
- Every direct HTTP/HTTPS source archive or header fetched by `scripts/build_deps.sh`.
- Every Nimony compiler toolchain archive fetched by `.github/workflows/ci-release.yml`.

### Explicitly Outside This Verification
1. **OS / distribution package managers:** Packages installed via `apt-get` (Ubuntu/Debian), Homebrew (macOS), or MSYS2 `pacman` (Windows UCRT64) — including `libenet-dev`, `libopenblas-dev`, `glslang-tools`, `spirv-cross`, `cmake`, `ninja`, C/C++ toolchains, and preinstalled MSYS2 `mingw-w64-ucrt-x86_64-sdl3` — rely on each distribution's package-signing and repository trust chain. `make deps` does not install or verify these system packages.
2. **Locally preinstalled or manually supplied prefixes (`SDL3_PREFIX`, `DEPS_DIR`):**
   - `scripts/build_deps.sh` verifies file completeness and version markers (`SDL_MAJOR/MINOR/MICRO_VERSION`, `IMGUI_VERSION`, `MA_VERSION_MAJOR/MINOR/REVISION`, `ENET_VERSION_MAJOR/MINOR/PATCH`, and for `cgltf.h` — which has no C preprocessor version macro — a `.pin-version` marker plus header version comment or an exact SHA-256 match against `cgltf-v1.15.h`) so partial or stale prefixes trigger a verified rebuild, while valid pinned prefixes reuse offline without network access.
   - Pre-built static/shared libraries (`.a`, `.so`, `.dylib`, `.dll.a`) inside a pre-existing local prefix are **not** cryptographically re-attested on offline reuse; if you do not trust an existing prefix, remove it and re-run `make deps`.
3. **CI runner infrastructure & GitHub Actions steps:** Workflow actions (`actions/checkout`, `actions/cache`, `msys2/setup-msys2`, etc.) and hosted runner images are outside `scripts/verify_sha256.sh`.

---

## 4. CI Cache Invalidation Policy

Pre-`#24` CI caches (`nimony-6.0.0-a02d1c5c4-*` and `deps-*`) were populated before download digest verification existed. To prevent old unverified caches from silently bypassing verification:

1. **Versioned cache keys:** Both `cache-nimony` and `cache-deps` in `.github/workflows/ci-release.yml` MUST bump their key namespace (e.g., `nimony-v2-...`, `deps-v2-...`) AND include `hashFiles('scripts/trusted_digests.sha256', 'scripts/verify_sha256.sh')` in the cache key.
2. **Automatic invalidation on updates:** Any version bump or digest update in `scripts/trusted_digests.sha256` changes the cache key hash, forcing a fresh download + `verify_sha256.sh` check before repopulating the cache.
3. **Restore trust boundary:** Once populated under a verified key, subsequent cache hits trust GitHub Actions' repository-scoped cache storage without re-downloading or re-hashing every cached binary on every run. To force a clean re-verification at any time, delete the cache entry in GitHub Actions or bump the cache key prefix.

---

## 5. Digest Update & Review Procedure

When bumping a dependency or Nimony toolchain version:

1. **Identify exact upstream source:** Record the release tag, exact download URL, and resolved Git commit SHA.
2. **Check publisher digests / signatures first:**
   - For GitHub Releases (`libsdl-org/SDL`, `nim-lang/nimony-website`), query the GitHub Release API:
     ```sh
     gh api repos/<owner>/<repo>/releases/tags/<tag> \
       --jq '.assets[] | {name, digest, size, browser_download_url}'
     ```
   - For SDL3, optionally verify the upstream `.sig` PGP signature against Sam Lantinga's release signing key in addition to the GitHub asset digest.
   - For tag archives or raw single-header files (`imgui`, `miniaudio`, `cgltf`, `enet`), confirm the tag resolves to the expected commit SHA (`gh api repos/<owner>/<repo>/git/ref/tags/<tag>`) and review the upstream changelog/diff before computing the SHA-256 of the downloaded file.
3. **Update pins atomically in one PR:**
   - Update version variables in `scripts/build_deps.sh` (or `NIMONY_VER` / `NIMONY_BASE_URL` in `.github/workflows/ci-release.yml`).
   - Update the digest and provenance comment in `scripts/trusted_digests.sha256`.
   - Update Section 1 of `docs/supply_chain.md`.
4. **Verify locally and in CI:**
   - Run `bash tests/test_wave6_deps.sh` to confirm negative mismatch rejection, completeness/version guards, and preflight diagnostics.
   - Confirm CI cache keys miss on the updated `scripts/trusted_digests.sha256` hash and that all three OS jobs (Linux, macOS, Windows) download, verify, and pass cleanly.
5. **Code review:** Reviewer independently verifies the upstream URL, commit SHA, and SHA-256 digest before approving.
