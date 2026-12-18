// cuBLAS GEMM throughput probe for stock-vs-unlocked Tensor Core comparison.
// Modes mirror the historical 8192^3 measurements:
//   FP16 in / FP16 accum, BF16 in / FP32 accum, FP16 in / FP32 accum,
//   TF32, FP32.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

#define CK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1);} } while (0)
#define CK_CUBLAS(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { \
  fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)s, __FILE__, __LINE__); exit(1);} } while (0)

enum bench_mode { FP16_FP16, BF16_FP32, FP16_FP32, TF32, FP32, MODE_COUNT };
static const char *mode_name[] = {
  "FP16 in / FP16 accum", "BF16 in / FP32 accum", "FP16 in / FP32 accum",
  "TF32 in / FP32 accum", "FP32 in / FP32 accum"
};

static void bench(cublasHandle_t h, int N, enum bench_mode mode, int iters)
{
  cudaDataType atype, ctype;
  cublasComputeType_t comp;
  size_t ab, cc;
  int half_alpha;

  switch (mode) {
  case FP16_FP16: atype = CUDA_R_16F;  ctype = CUDA_R_16F;  comp = CUBLAS_COMPUTE_16F;         ab = 2; cc = 2; half_alpha = 1; break;
  case BF16_FP32: atype = CUDA_R_16BF; ctype = CUDA_R_32F;  comp = CUBLAS_COMPUTE_32F;         ab = 2; cc = 4; half_alpha = 0; break;
  case FP16_FP32: atype = CUDA_R_16F;  ctype = CUDA_R_32F;  comp = CUBLAS_COMPUTE_32F;         ab = 2; cc = 4; half_alpha = 0; break;
  case TF32:      atype = CUDA_R_32F;  ctype = CUDA_R_32F;  comp = CUBLAS_COMPUTE_32F_FAST_TF32; ab = 4; cc = 4; half_alpha = 0; break;
  default:        atype = CUDA_R_32F;  ctype = CUDA_R_32F;  comp = CUBLAS_COMPUTE_32F;         ab = 4; cc = 4; half_alpha = 0; break;
  }

  void *A, *B, *C;
  CK_CUDA(cudaMalloc(&A, (size_t)N * N * ab));
  CK_CUDA(cudaMalloc(&B, (size_t)N * N * ab));
  CK_CUDA(cudaMalloc(&C, (size_t)N * N * cc));
  CK_CUDA(cudaMemset(A, 1, (size_t)N * N * ab));
  CK_CUDA(cudaMemset(B, 1, (size_t)N * N * ab));

  half halpha = __float2half_rn(1.0f), hbeta = __float2half_rn(0.0f);
  float falpha = 1.0f, fbeta = 0.0f;
  const void *pa = half_alpha ? (const void *)&halpha : (const void *)&falpha;
  const void *pb = half_alpha ? (const void *)&hbeta  : (const void *)&fbeta;

  CK_CUBLAS(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));
  for (int i = 0; i < 3; i++)
    CK_CUBLAS(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, pa,
                           A, atype, N, B, atype, N, pb, C, ctype, N,
                           comp, CUBLAS_GEMM_DEFAULT));

  cudaEvent_t st, en;
  CK_CUDA(cudaEventCreate(&st));
  CK_CUDA(cudaEventCreate(&en));
  CK_CUDA(cudaEventRecord(st));
  for (int i = 0; i < iters; i++)
    CK_CUBLAS(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, pa,
                           A, atype, N, B, atype, N, pb, C, ctype, N,
                           comp, CUBLAS_GEMM_DEFAULT));
  CK_CUDA(cudaEventRecord(en));
  CK_CUDA(cudaEventSynchronize(en));
  float ms = 0;
  CK_CUDA(cudaEventElapsedTime(&ms, st, en));
  double tflops = 2.0 * (double)N * N * N * iters / (ms * 1e-3) / 1e12;
  printf("%-24s N=%d iters=%d  %.2f ms/iter  %.2f TFLOPS\n",
         mode_name[mode], N, iters, ms / iters, tflops);

  CK_CUDA(cudaEventDestroy(st));
  CK_CUDA(cudaEventDestroy(en));
  CK_CUDA(cudaFree(A));
  CK_CUDA(cudaFree(B));
  CK_CUDA(cudaFree(C));
}

int main(int argc, char **argv)
{
  int N = argc > 1 ? atoi(argv[1]) : 8192;
  int iters = argc > 2 ? atoi(argv[2]) : 8;
  cublasHandle_t h;
  int dev = 0;
  if (argc > 3)
    dev = atoi(argv[3]);

  CK_CUDA(cudaSetDevice(dev));
  cudaDeviceProp p;
  CK_CUDA(cudaGetDeviceProperties(&p, dev));
  printf("GPU %d: %s  SM %d.%d  SMs=%d  clock=%d kHz\n", dev, p.name,
         p.major, p.minor, p.multiProcessorCount, p.clockRate);
  CK_CUBLAS(cublasCreate(&h));

  for (int m = 0; m < MODE_COUNT; m++)
    bench(h, N, (enum bench_mode)m, iters);

  CK_CUBLAS(cublasDestroy(h));
  return 0;
}
