{.passL: "-lopenblas".}

const
  CblasRowMajor* = 101'i32
  CblasNoTrans* = 111'i32
  CblasTrans* = 112'i32

proc cblas_sgemm*(order, transA, transB, m, n, k: int32;
                  alpha: float32; a: ptr float32; lda: int32;
                  b: ptr float32; ldb: int32;
                  beta: float32; c: ptr float32; ldc: int32) {.importc: "cblas_sgemm", cdecl.}

proc openblas_set_num_threads*(num_threads: int32) {.importc: "openblas_set_num_threads", cdecl.}
proc openblas_get_num_threads*(): int32 {.importc: "openblas_get_num_threads", cdecl.}
