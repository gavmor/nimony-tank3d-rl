#!/usr/bin/env sh
# Portable POSIX SHA-256 verifier for downloaded build inputs (Issue #24).
# Supports sha256sum (Linux/MSYS2), shasum -a 256 (macOS), and openssl dgst -sha256.
#
# Usage:
#   scripts/verify_sha256.sh [--manifest <file>] [--rm-on-fail] <artifact-name> <file-path>
#   scripts/verify_sha256.sh --expected <sha256-hex> [--rm-on-fail] <artifact-name> <file-path>
#   scripts/verify_sha256.sh --lookup [--manifest <file>] <artifact-name>

set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MANIFEST="${TRUSTED_DIGESTS_FILE:-$SCRIPT_DIR/trusted_digests.sha256}"
EXPECTED=""
RM_ON_FAIL=0
LOOKUP_ONLY=0

usage() {
  cat >&2 <<'EOF'
Usage:
  scripts/verify_sha256.sh [--manifest <file>] [--rm-on-fail] <artifact-name> <file-path>
  scripts/verify_sha256.sh --expected <sha256-hex> [--rm-on-fail] <artifact-name> <file-path>
  scripts/verify_sha256.sh --lookup [--manifest <file>] <artifact-name>
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --manifest)
      [ $# -ge 2 ] || { echo "ERROR: --manifest requires a path" >&2; exit 2; }
      MANIFEST="$2"
      shift 2
      ;;
    --expected)
      [ $# -ge 2 ] || { echo "ERROR: --expected requires a 64-hex SHA-256 digest" >&2; exit 2; }
      EXPECTED="$2"
      shift 2
      ;;
    --rm-on-fail)
      RM_ON_FAIL=1
      shift
      ;;
    --lookup)
      LOOKUP_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      break
      ;;
    -*)
      echo "ERROR: unknown option: $1" >&2
      usage
      exit 2
      ;;
    *)
      break
      ;;
  esac
done

normalize_hex() {
  printf '%s' "$1" | tr 'A-F' 'a-f' | tr -d '\r\n'
}

is_valid_sha256() {
  case "$1" in
    *[!0-9a-f]*) return 1 ;;
  esac
  [ "${#1}" -eq 64 ]
}

lookup_expected() {
  _art="$1"
  _mf="$2"
  if [ ! -f "$_mf" ]; then
    echo "ERROR: trusted digest manifest not found: $_mf" >&2
    return 1
  fi
  _matches="$(awk -v target="$_art" '
    /^[[:space:]]*#/ || /^[[:space:]]*$/ { next }
    {
      sub(/\r$/, "")
      if (NF >= 2 && $2 == target) {
        print $1
      }
    }
  ' "$_mf")"
  _count="$(printf '%s\n' "$_matches" | awk 'NF { c++ } END { print c + 0 }')"
  if [ "$_count" -eq 0 ]; then
    echo "ERROR: no trusted SHA-256 digest pinned for '$_art' in $_mf" >&2
    return 1
  fi
  if [ "$_count" -gt 1 ]; then
    echo "ERROR: duplicate SHA-256 digest entries for '$_art' in $_mf" >&2
    return 1
  fi
  normalize_hex "$_matches"
}

compute_sha256() {
  _file="$1"
  _tool="${SHA256_TOOL:-auto}"
  case "$_tool" in
    auto)
      if command -v sha256sum >/dev/null 2>&1; then
        _raw="$(sha256sum "$_file" | awk '{print $1}')"
      elif command -v shasum >/dev/null 2>&1; then
        _raw="$(shasum -a 256 "$_file" | awk '{print $1}')"
      elif command -v openssl >/dev/null 2>&1; then
        _raw="$(openssl dgst -sha256 "$_file" | awk '{print $NF}')"
      else
        echo "ERROR: no SHA-256 tool found (tried sha256sum, shasum, openssl)" >&2
        return 1
      fi
      ;;
    sha256sum)
      _raw="$(sha256sum "$_file" | awk '{print $1}')"
      ;;
    shasum)
      _raw="$(shasum -a 256 "$_file" | awk '{print $1}')"
      ;;
    openssl)
      _raw="$(openssl dgst -sha256 "$_file" | awk '{print $NF}')"
      ;;
    *)
      echo "ERROR: unsupported SHA256_TOOL='$_tool' (expected auto, sha256sum, shasum, openssl)" >&2
      return 2
      ;;
  esac
  normalize_hex "$_raw"
}

if [ "$LOOKUP_ONLY" -eq 1 ]; then
  if [ $# -ne 1 ]; then
    usage
    exit 2
  fi
  DIGEST="$(lookup_expected "$1" "$MANIFEST")"
  if ! is_valid_sha256 "$DIGEST"; then
    echo "ERROR: invalid SHA-256 digest format for '$1' in $MANIFEST: '$DIGEST'" >&2
    exit 1
  fi
  printf '%s\n' "$DIGEST"
  exit 0
fi

if [ $# -ne 2 ]; then
  usage
  exit 2
fi

ARTIFACT="$1"
FILE_PATH="$2"

fail_verify() {
  if [ "$RM_ON_FAIL" -eq 1 ] && [ -e "$FILE_PATH" ]; then
    rm -f "$FILE_PATH"
  fi
  exit 1
}

if [ ! -f "$FILE_PATH" ]; then
  echo "ERROR: cannot verify '$ARTIFACT': file does not exist: $FILE_PATH" >&2
  exit 1
fi

if [ -n "$EXPECTED" ]; then
  EXPECTED="$(normalize_hex "$EXPECTED")"
else
  EXPECTED="$(lookup_expected "$ARTIFACT" "$MANIFEST")" || fail_verify
fi

if ! is_valid_sha256 "$EXPECTED"; then
  echo "ERROR: expected SHA-256 for '$ARTIFACT' is not a 64-hex string: '$EXPECTED'" >&2
  fail_verify
fi

ACTUAL="$(compute_sha256 "$FILE_PATH")" || fail_verify
if ! is_valid_sha256 "$ACTUAL"; then
  echo "ERROR: computed SHA-256 for '$ARTIFACT' ($FILE_PATH) is invalid: '$ACTUAL'" >&2
  fail_verify
fi

if [ "$ACTUAL" != "$EXPECTED" ]; then
  echo "ERROR: SHA-256 digest mismatch for '$ARTIFACT' ($FILE_PATH)!" >&2
  echo "  expected: $EXPECTED" >&2
  echo "  actual:   $ACTUAL" >&2
  if [ "$RM_ON_FAIL" -eq 1 ]; then
    echo "  action:   deleting untrusted file $FILE_PATH" >&2
  fi
  fail_verify
fi

echo "Verified SHA-256 ($ARTIFACT): $ACTUAL"
