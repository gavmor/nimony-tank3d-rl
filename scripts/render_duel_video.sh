#!/usr/bin/env bash
# Render a 15-second (450-frame @ 30 fps) 1280x720 H.264 showcase video of two
# DR-PPO (Hid=256 duel) tanks racing, rutting soil, and firing HE crater shells.
# Doubles as a heavy end-to-end visual smoketest for Vulkan SDL_gpu, glTF 2.0,
# PCF shadows, Dear ImGui, VFX particles, audio dedup, and PPO2 inference.
set -euo pipefail

OUT_MP4="build/dist/duel-ppo-race.mp4"
EXTRA_ARGS=()
if [ -n "${DUEL_VIDEO_ARGS:-}" ]; then
  # Intentional word-splitting of space-separated CLI flags in DUEL_VIDEO_ARGS
  read -r -a ENV_EXTRA_ARGS <<< "$DUEL_VIDEO_ARGS"
  EXTRA_ARGS+=("${ENV_EXTRA_ARGS[@]}")
fi
if [ "$#" -gt 0 ]; then
  case "$1" in
    --*) ;;
    *)
      OUT_MP4="$1"
      shift
      ;;
  esac
fi
if [ "$#" -gt 0 ]; then
  EXTRA_ARGS+=("$@")
fi

FRAMES="${DUEL_VIDEO_FRAMES:-450}"
BIN="${DUEL_VIDEO_BIN:-./build/tank_client_full}"
WEIGHTS="${DUEL_VIDEO_WEIGHTS:-assets/ppo_weights_h256_duel.bin}"
CAM="${DUEL_VIDEO_CAM:-overview}"

mkdir -p "$(dirname "$OUT_MP4")" build
RAW_RGBA="build/duel_ppo_race.rgba"
LOG_FILE="build/duel_ppo_race.log"
trap 'rm -f "$RAW_RGBA"' EXIT

echo "=== Rendering ${FRAMES}-frame DR-PPO duel showcase (${CAM}, 1280x720 @ 30fps) ==="
SDL_VIDEODRIVER=offscreen "$BIN" \
  --spectate \
  --weights:"$WEIGHTS" \
  --cam:"$CAM" \
  --record-rgba:"$RAW_RGBA" \
  --steps:"$FRAMES" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} 2>&1 | tee "$LOG_FILE"

# Heavy smoketest assertions on render log & raw capture
grep -q "Loaded PPO policy: .*Hid=256" "$LOG_FILE" || { echo "FAIL: Hid=256 duel policy did not load" >&2; exit 1; }
grep -q "Loaded glTF 2.0 articulated tank: assets/tank.glb" "$LOG_FILE" || { echo "FAIL: glTF tank asset did not load" >&2; exit 1; }
grep -q "Recorded ${FRAMES} RGBA8 frames (1280x720)" "$LOG_FILE" || { echo "FAIL: expected ${FRAMES} recorded frames" >&2; exit 1; }

EXPECTED_BYTES=$((1280 * 720 * 4 * FRAMES))
ACTUAL_BYTES=$(stat -c%s "$RAW_RGBA" 2>/dev/null || stat -f%z "$RAW_RGBA")
if [ "$ACTUAL_BYTES" -ne "$EXPECTED_BYTES" ]; then
  echo "FAIL: raw RGBA size mismatch (got $ACTUAL_BYTES, expected $EXPECTED_BYTES)" >&2
  exit 1
fi

# Verify non-blank frames and genuine motion across start/middle/end frames
python3 - "$RAW_RGBA" "$FRAMES" "$LOG_FILE" <<'PY'
import re, sys

raw_path, frames, log_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
log_txt = open(log_path).read()

m_carved = re.search(r"carved=([0-9.]+)\s+m3", log_txt)
if not m_carved or float(m_carved.group(1)) < 10.0:
    sys.exit(f"FAIL: carved soil too small in duel smoketest ({m_carved.group(1) if m_carved else 'missing'})")

m_audio = re.search(r"cannons=([0-9]+)\s+impacts=([0-9]+)", log_txt)
if not m_audio or int(m_audio.group(1)) < 1 or int(m_audio.group(2)) < 1:
    sys.exit("FAIL: expected at least 1 HE cannon shot and crater impact during duel race")

frame_bytes = 1280 * 720 * 4
sample_indices = [0, frames // 2, frames - 1]
samples = []
with open(raw_path, "rb") as f:
    for idx in sample_indices:
        f.seek(idx * frame_bytes)
        buf = f.read(frame_bytes)
        # Stride-sample RGB channels across the 1280x720 frame
        stride = 4096
        rgb = [buf[i] for i in range(0, len(buf), stride)]
        uniq = len(set(rgb))
        mean = sum(rgb) / len(rgb)
        if uniq < 12 or mean < 8.0 or mean > 248.0:
            sys.exit(f"FAIL: frame {idx} looks blank/degenerate (uniq={uniq}, mean={mean:.1f})")
        samples.append(rgb)

diff_mid = sum(abs(a - b) for a, b in zip(samples[0], samples[1])) / len(samples[0])
diff_end = sum(abs(a - b) for a, b in zip(samples[1], samples[2])) / len(samples[1])
if diff_mid < 0.8 or diff_end < 0.8:
    sys.exit(f"FAIL: video appears frozen (diff_mid={diff_mid:.2f}, diff_end={diff_end:.2f})")

print(f"PASS [visual-smoketest]: carved={m_carved.group(1)} m3, cannons={m_audio.group(1)}, impacts={m_audio.group(2)}, motion=({diff_mid:.2f}, {diff_end:.2f})")
PY

ffmpeg -y -loglevel warning \
  -f rawvideo -pix_fmt rgba -s 1280x720 -r 30 -i "$RAW_RGBA" \
  -c:v libx264 -preset medium -crf 21 -pix_fmt yuv420p -movflags +faststart \
  "$OUT_MP4"

rm -f "$RAW_RGBA"

# Validate encoded MP4 stream metadata
PROBE=$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,nb_frames -of csv=p=0 "$OUT_MP4")
echo "Encoded MP4: $OUT_MP4 ($PROBE)"
case "$PROBE" in
  h264,1280,720,"$FRAMES") ;;
  *) echo "FAIL: unexpected ffprobe stream metadata: $PROBE" >&2; exit 1 ;;
esac
ls -lh "$OUT_MP4"
