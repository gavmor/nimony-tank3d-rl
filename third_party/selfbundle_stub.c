/* Self-contained single-file Linux ELF bundle launcher for nimony-tank3d-rl.
 *
 * Links ONLY against libc.so.6 (no FUSE, no libz, no tar/sh subprocesses).
 * On first launch (~8 ms), verifies the embedded FNV-1a64 payload integrity,
 * atomically extracts tank_client_full + lib/ + assets/ + build/shaders/ into
 * ${XDG_CACHE_HOME:-$HOME/.cache}/nimony-tank3d-rl/<hash16>/, sets
 * TANK3D_DATA_DIR=<cache_dir> (preserving the caller's working directory), and
 * execv()s tank_client_full with all original CLI arguments intact.
 * Subsequent launches skip extraction (0 ms) via the atomic `.ready` marker.
 *
 * Binary layout:
 *   [ELF stub bytes]
 *   [Payload: u32 entry_count, repeated { u32 path_len, u32 mode, u64 size, path, data }]
 *   [32-byte trailer: "NT3DBDL1" (8B) | u64 payload_offset | u64 payload_size | u64 payload_fnv64]
 */

#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#define TRAILER_SIZE 32U
#define TRAILER_MAGIC "NT3DBDL1"
#define MAX_ENTRIES 1024U
#define MAX_REL_PATH 512U
#define IO_BUF_SIZE 65536U
#define ENTRY_BIN "tank_client_full"

typedef struct {
  uint64_t payload_offset;
  uint64_t payload_size;
  uint64_t payload_hash;
} BundleTrailer;

static uint32_t read_u32_le(const uint8_t *p) {
  return ((uint32_t)p[0]) |
         ((uint32_t)p[1] << 8) |
         ((uint32_t)p[2] << 16) |
         ((uint32_t)p[3] << 24);
}

static uint64_t read_u64_le(const uint8_t *p) {
  return ((uint64_t)read_u32_le(p)) |
         ((uint64_t)read_u32_le(p + 4) << 32);
}

static bool read_exact(int fd, void *buf, size_t n) {
  uint8_t *p = (uint8_t *)buf;
  size_t got = 0;
  while (got < n) {
    ssize_t r = read(fd, p + got, n - got);
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    got += (size_t)r;
  }
  return true;
}

static bool write_exact(int fd, const void *buf, size_t n) {
  const uint8_t *p = (const uint8_t *)buf;
  size_t sent = 0;
  while (sent < n) {
    ssize_t w = write(fd, p + sent, n - sent);
    if (w < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    sent += (size_t)w;
  }
  return true;
}

static uint64_t fnv1a64_update(uint64_t h, const uint8_t *data, size_t len) {
  for (size_t i = 0; i < len; i++) {
    h ^= (uint64_t)data[i];
    h *= 1099511628211ULL;
  }
  return h;
}

static bool verify_payload_hash(int fd, uint64_t offset, uint64_t size, uint64_t expected) {
  if (lseek(fd, (off_t)offset, SEEK_SET) < 0) return false;
  uint8_t buf[IO_BUF_SIZE];
  uint64_t h = 14695981039346656037ULL;
  uint64_t rem = size;
  while (rem > 0) {
    size_t chunk = rem > IO_BUF_SIZE ? IO_BUF_SIZE : (size_t)rem;
    if (!read_exact(fd, buf, chunk)) return false;
    h = fnv1a64_update(h, buf, chunk);
    rem -= chunk;
  }
  return h == expected;
}

static bool parse_trailer(int fd, BundleTrailer *out) {
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < (off_t)TRAILER_SIZE) return false;
  uint64_t fsize = (uint64_t)st.st_size;
  if (lseek(fd, (off_t)(fsize - TRAILER_SIZE), SEEK_SET) < 0) return false;
  uint8_t raw[TRAILER_SIZE];
  if (!read_exact(fd, raw, TRAILER_SIZE)) return false;
  if (memcmp(raw, TRAILER_MAGIC, 8) != 0) return false;
  out->payload_offset = read_u64_le(raw + 8);
  out->payload_size = read_u64_le(raw + 16);
  out->payload_hash = read_u64_le(raw + 24);
  if (out->payload_size < 4 || out->payload_offset > fsize - TRAILER_SIZE) return false;
  if (out->payload_size > (fsize - TRAILER_SIZE) - out->payload_offset) return false;
  if (out->payload_offset + out->payload_size + TRAILER_SIZE != fsize) return false;
  return true;
}

static bool is_safe_rel_path(const char *p, size_t len) {
  if (len == 0 || len >= MAX_REL_PATH || p[0] == '/') return false;
  size_t seg_start = 0;
  for (size_t i = 0; i <= len; i++) {
    char c = (i < len) ? p[i] : '/';
    if (c == '\0' || c == '\\') return false;
    if (c == '/') {
      size_t seg_len = i - seg_start;
      if (seg_len == 0) return false;
      if ((seg_len == 1 && p[seg_start] == '.') ||
          (seg_len == 2 && p[seg_start] == '.' && p[seg_start + 1] == '.')) {
        return false;
      }
      seg_start = i + 1;
    }
  }
  return true;
}

static bool mkdir_p(const char *path, mode_t mode) {
  char tmp[PATH_MAX];
  size_t len = strlen(path);
  if (len == 0 || len >= sizeof(tmp)) return false;
  memcpy(tmp, path, len + 1);
  for (size_t i = 1; i < len; i++) {
    if (tmp[i] == '/') {
      tmp[i] = '\0';
      if (mkdir(tmp, mode) != 0 && errno != EEXIST) return false;
      tmp[i] = '/';
    }
  }
  if (mkdir(tmp, mode) != 0 && errno != EEXIST) return false;
  return true;
}

static bool ensure_parent_dirs(const char *file_path) {
  char dir[PATH_MAX];
  size_t len = strlen(file_path);
  if (len == 0 || len >= sizeof(dir)) return false;
  memcpy(dir, file_path, len + 1);
  char *slash = strrchr(dir, '/');
  if (!slash || slash == dir) return true;
  *slash = '\0';
  return mkdir_p(dir, 0755);
}

static bool extract_payload(int src_fd, const BundleTrailer *tr, const char *stage_dir) {
  if (!mkdir_p(stage_dir, 0755)) return false;
  if (lseek(src_fd, (off_t)tr->payload_offset, SEEK_SET) < 0) return false;

  uint8_t hdr4[4];
  if (!read_exact(src_fd, hdr4, 4)) return false;
  uint32_t count = read_u32_le(hdr4);
  if (count == 0 || count > MAX_ENTRIES) return false;

  uint64_t consumed = 4;
  uint8_t buf[IO_BUF_SIZE];
  for (uint32_t i = 0; i < count; i++) {
    uint8_t ehdr[16];
    if (tr->payload_size - consumed < 16 || !read_exact(src_fd, ehdr, 16)) return false;
    consumed += 16;
    uint32_t plen = read_u32_le(ehdr);
    uint32_t mode = read_u32_le(ehdr + 4) & 0777U;
    uint64_t fsize = read_u64_le(ehdr + 8);
    if (plen == 0 || plen >= MAX_REL_PATH || tr->payload_size - consumed < plen) return false;

    char rel[MAX_REL_PATH];
    if (!read_exact(src_fd, rel, plen)) return false;
    rel[plen] = '\0';
    consumed += plen;
    if (!is_safe_rel_path(rel, plen)) return false;
    if (fsize > tr->payload_size - consumed) return false;

    char full[PATH_MAX];
    int n = snprintf(full, sizeof(full), "%s/%s", stage_dir, rel);
    if (n <= 0 || (size_t)n >= sizeof(full)) return false;
    if (!ensure_parent_dirs(full)) return false;

    int dst = open(full, O_WRONLY | O_CREAT | O_TRUNC, (mode_t)(mode | 0600U));
    if (dst < 0) return false;
    uint64_t rem = fsize;
    while (rem > 0) {
      size_t chunk = rem > IO_BUF_SIZE ? IO_BUF_SIZE : (size_t)rem;
      if (!read_exact(src_fd, buf, chunk) || !write_exact(dst, buf, chunk)) {
        close(dst);
        return false;
      }
      rem -= chunk;
    }
    if (fchmod(dst, (mode_t)mode) != 0) {
      close(dst);
      return false;
    }
    if (close(dst) != 0) return false;
    consumed += fsize;
  }

  if (consumed != tr->payload_size) return false;

  char ready[PATH_MAX];
  int rn = snprintf(ready, sizeof(ready), "%s/.ready", stage_dir);
  if (rn <= 0 || (size_t)rn >= sizeof(ready)) return false;
  int rfd = open(ready, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (rfd < 0) return false;
  bool ok = write_exact(rfd, "ok\n", 3);
  if (close(rfd) != 0) ok = false;
  return ok;
}

static bool cache_is_ready(const char *cache_dir) {
  char ready[PATH_MAX];
  char bin[PATH_MAX];
  int n1 = snprintf(ready, sizeof(ready), "%s/.ready", cache_dir);
  int n2 = snprintf(bin, sizeof(bin), "%s/%s", cache_dir, ENTRY_BIN);
  if (n1 <= 0 || (size_t)n1 >= sizeof(ready) || n2 <= 0 || (size_t)n2 >= sizeof(bin)) return false;
  return access(ready, R_OK) == 0 && access(bin, X_OK) == 0;
}

static bool choose_cache_root(char *out, size_t out_sz) {
  const char *xdg = getenv("XDG_CACHE_HOME");
  if (xdg && xdg[0] == '/') {
    int n = snprintf(out, out_sz, "%s/nimony-tank3d-rl", xdg);
    if (n > 0 && (size_t)n < out_sz && mkdir_p(out, 0755)) return true;
  }
  const char *home = getenv("HOME");
  if (home && home[0] == '/') {
    int n = snprintf(out, out_sz, "%s/.cache/nimony-tank3d-rl", home);
    if (n > 0 && (size_t)n < out_sz && mkdir_p(out, 0755)) return true;
  }
  int n = snprintf(out, out_sz, "/tmp/nimony-tank3d-rl-%lu", (unsigned long)getuid());
  return n > 0 && (size_t)n < out_sz && mkdir_p(out, 0700);
}

int main(int argc, char **argv) {
  int fd = open("/proc/self/exe", O_RDONLY);
  if (fd < 0) {
    fprintf(stderr, "ERROR: unable to open /proc/self/exe: %s\n", strerror(errno));
    return 1;
  }

  BundleTrailer tr;
  if (!parse_trailer(fd, &tr)) {
    fprintf(stderr, "ERROR: invalid or truncated nimony-tank3d-rl single-file bundle trailer\n");
    close(fd);
    return 1;
  }

  char cache_root[PATH_MAX];
  if (!choose_cache_root(cache_root, sizeof(cache_root))) {
    fprintf(stderr, "ERROR: unable to create cache directory for nimony-tank3d-rl\n");
    close(fd);
    return 1;
  }

  char cache_dir[PATH_MAX];
  int cn = snprintf(cache_dir, sizeof(cache_dir), "%s/%016" PRIx64, cache_root, tr.payload_hash);
  if (cn <= 0 || (size_t)cn >= sizeof(cache_dir)) {
    fprintf(stderr, "ERROR: cache directory path too long\n");
    close(fd);
    return 1;
  }

  if (argc == 2 && strcmp(argv[1], "--bundle-info") == 0) {
    printf("bundle_magic=%s payload_offset=%" PRIu64 " payload_size=%" PRIu64
           " payload_fnv64=%016" PRIx64 " cache_dir=%s cached=%s\n",
           TRAILER_MAGIC, tr.payload_offset, tr.payload_size, tr.payload_hash,
           cache_dir, cache_is_ready(cache_dir) ? "true" : "false");
    close(fd);
    return 0;
  }

  if (!cache_is_ready(cache_dir)) {
    if (!verify_payload_hash(fd, tr.payload_offset, tr.payload_size, tr.payload_hash)) {
      fprintf(stderr, "ERROR: embedded bundle payload failed FNV-1a64 integrity verification (corrupted download?)\n");
      close(fd);
      return 1;
    }

    char stage_dir[PATH_MAX];
    int sn = snprintf(stage_dir, sizeof(stage_dir), "%s.tmp.%lu", cache_dir, (unsigned long)getpid());
    if (sn <= 0 || (size_t)sn >= sizeof(stage_dir)) {
      fprintf(stderr, "ERROR: staging path too long\n");
      close(fd);
      return 1;
    }

    if (!extract_payload(fd, &tr, stage_dir)) {
      fprintf(stderr, "ERROR: failed to extract embedded bundle payload into %s\n", stage_dir);
      close(fd);
      return 1;
    }

    if (rename(stage_dir, cache_dir) != 0) {
      if (!cache_is_ready(cache_dir)) {
        /* Fallback when a concurrent extract or stale partial dir collided: run from stage_dir. */
        memcpy(cache_dir, stage_dir, strlen(stage_dir) + 1);
      }
    }
  }
  close(fd);

  char target_bin[PATH_MAX];
  int bn = snprintf(target_bin, sizeof(target_bin), "%s/%s", cache_dir, ENTRY_BIN);
  if (bn <= 0 || (size_t)bn >= sizeof(target_bin)) {
    fprintf(stderr, "ERROR: target binary path too long\n");
    return 1;
  }

  if (setenv("TANK3D_DATA_DIR", cache_dir, 1) != 0) {
    fprintf(stderr, "ERROR: failed to set TANK3D_DATA_DIR\n");
    return 1;
  }

  argv[0] = target_bin;
  execv(target_bin, argv);
  fprintf(stderr, "ERROR: execv(%s) failed: %s\n", target_bin, strerror(errno));
  return 127;
}
