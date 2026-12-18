#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#define CHECK(call) do {cudaError_t e=(call); if(e!=cudaSuccess){fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(e));return 1;}}while(0)
__global__ void square(unsigned *out){unsigned i=blockDim.x*blockIdx.x+threadIdx.x;out[i]=i*i;}
int main(){
  unsigned *p,h[4096]; cudaDeviceProp prop; int rt,drv;
  CHECK(cudaGetDeviceProperties(&prop,0)); CHECK(cudaRuntimeGetVersion(&rt));CHECK(cudaDriverGetVersion(&drv));
  CHECK(cudaMalloc(&p,sizeof h)); square<<<16,256>>>(p);CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());CHECK(cudaMemcpy(h,p,sizeof h,cudaMemcpyDeviceToHost));CHECK(cudaFree(p));
  int bad=0; for(unsigned i=0;i<4096;i++) bad+=h[i]!=i*i;
  printf("%s | sm_%d%d | runtime %d | driver API %d | mismatches %d/4096\n",prop.name,prop.major,prop.minor,rt,drv,bad);
  return bad!=0;
}
