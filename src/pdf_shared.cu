/*----------------------------------------------------------------------
pdf_shared.cu: pair distribution function on the GPU using
block-local shared-memory histograms.

Each thread block builds a private histogram in __shared__ memory
(fast on-chip atomics, contention only among the block's own threads),
then merges it into the global histogram once, one atomicAdd per
nonzero bin per block.

Same input (pos.d), pair decomposition, and launch shape as
pdf_global.cu, so timings are directly comparable.
Output: pdf_shared.d
----------------------------------------------------------------------*/
#include <stdio.h>
#include <math.h>
#include <time.h>
#include <stdlib.h>
#include <cuda.h>

#ifndef NHBIN
#define NHBIN 2000  // Histogram size (override with nvcc -DNHBIN=...)
#endif

float al[3];        // Simulation box lengths
int n;              // Number of atoms
float *r;           // Atomic position array
FILE *fp;

__constant__ float DALTH[3];
__constant__ int DN;
__constant__ float DDRH;

__device__ float d_SignR(float v,float x) {if (x > 0) return v; else return -v;}

__global__ void gpu_histogram_shared_kernel(float *r,unsigned long long *nhis) {
    // Block-private histogram, sized at launch (NHBIN*sizeof(unsigned int) bytes)
    extern __shared__ unsigned int shist[];

    int tid = threadIdx.y*blockDim.x+threadIdx.x;  // Flat thread ID within block
    int nthreads = blockDim.x*blockDim.y;

    // 1. Zero the shared histogram (threads stride over the bins)
    for (int ih=tid; ih<NHBIN; ih+=nthreads) shist[ih] = 0;
    __syncthreads();

    // 2. Same (i,j) tiling as pdf_global.cu
    int iBlockBegin = (DN/gridDim.x)*blockIdx.x;
    int iBlockEnd = (DN/gridDim.x)*(blockIdx.x+1);
    if (blockIdx.x == gridDim.x-1) iBlockEnd = DN;

    int jBlockBegin = (DN/gridDim.y)*blockIdx.y;
    int jBlockEnd = (DN/gridDim.y)*(blockIdx.y+1);
    if (blockIdx.y == gridDim.y-1) jBlockEnd = DN;

    for (int i=iBlockBegin+threadIdx.x; i<iBlockEnd; i+=blockDim.x) {
        for (int j=jBlockBegin+threadIdx.y; j<jBlockEnd; j+=blockDim.y) {
            if (i<j) {
                float rij = 0.0;
                for (int a=0; a<3; a++) {
                    float dr = r[3*i+a]-r[3*j+a];
                    /* Periodic boundary condition */
                    dr = dr-d_SignR(DALTH[a],dr-DALTH[a])-d_SignR(DALTH[a],dr+DALTH[a]);
                    rij += dr*dr;
                }
                rij = sqrt(rij);
                int ih = rij/DDRH;
                if (ih >= NHBIN) ih = NHBIN-1;  // Guard against rounding at rij == RHMAX
                atomicAdd(&shist[ih],1u);       // On-chip atomic
            }
        }
    }
    __syncthreads();  // Block's histogram is complete

    // 3. Merge into the global histogram: one global atomic per nonzero bin
    for (int ih=tid; ih<NHBIN; ih+=nthreads)
        if (shist[ih] > 0) atomicAdd(&nhis[ih],(unsigned long long)shist[ih]);
}

/*--------------------------------------------------------------------*/
void histogram() {
/*--------------------------------------------------------------------*/
  float alth[3];
  unsigned long long *nhis;      // Histogram (host)
  float *dev_r;                  // Atomic positions (device)
  unsigned long long *dev_nhis;  // Histogram (device)

  for (int a=0; a<3; a++) alth[a] = 0.5*al[a];
  float rhmax = sqrt(alth[0]*alth[0]+alth[1]*alth[1]+alth[2]*alth[2]);
  float drh = rhmax/NHBIN;

  dim3 numBlocks(8,8,1);
  dim3 threads_per_block(16,16,1);
  size_t shmem = NHBIN*sizeof(unsigned int);

  /* The whole histogram must fit in one block's shared memory */
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop,0);
  if (shmem > prop.sharedMemPerBlock) {
    fprintf(stderr,"NHBIN=%d needs %zu B of shared memory; device allows %zu B per block\n",
            NHBIN,shmem,prop.sharedMemPerBlock);
    exit(1);
  }

  nhis = (unsigned long long*)malloc(sizeof(unsigned long long)*NHBIN);
  cudaMalloc((void**)&dev_r,sizeof(float)*3*n);
  cudaMalloc((void**)&dev_nhis,sizeof(unsigned long long)*NHBIN);
  cudaMemcpy(dev_r,r,3*n*sizeof(float),cudaMemcpyHostToDevice);
  cudaMemset(dev_nhis,0,NHBIN*sizeof(unsigned long long));

  cudaMemcpyToSymbol(DALTH,alth,sizeof(float)*3,0,cudaMemcpyHostToDevice);
  cudaMemcpyToSymbol(DN,&n,sizeof(int),0,cudaMemcpyHostToDevice);
  cudaMemcpyToSymbol(DDRH,&drh,sizeof(float),0,cudaMemcpyHostToDevice);

  /* Time the kernel alone with CUDA events */
  cudaEvent_t start,stop;
  cudaEventCreate(&start); cudaEventCreate(&stop);
  cudaEventRecord(start);
  gpu_histogram_shared_kernel<<<numBlocks,threads_per_block,shmem>>>(dev_r,dev_nhis);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms;
  cudaEventElapsedTime(&ms,start,stop);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {fprintf(stderr,"CUDA error: %s\n",cudaGetErrorString(err)); exit(1);}
  printf("Kernel time (s) = %le\n",ms/1000.0);

  cudaMemcpy(nhis,dev_nhis,NHBIN*sizeof(unsigned long long),cudaMemcpyDeviceToHost);
  cudaFree(dev_r);
  cudaFree(dev_nhis);

  float density = n/(al[0]*al[1]*al[2]);
  fp = fopen("pdf_shared.d","w");
  for (int ih=0; ih<NHBIN; ih++) {
    float gr = (double)nhis[ih]/(2*M_PI*pow((ih+0.5)*drh,2)*drh*density*n);
    fprintf(fp,"%e\t%e\n",(ih+0.5)*drh,gr);
  }
  fclose(fp);
  free(nhis);
}

/*--------------------------------------------------------------------*/
int main() {
/*--------------------------------------------------------------------*/
  fp = fopen("pos.d","r");
  fscanf(fp,"%f %f %f",&(al[0]),&(al[1]),&(al[2]));
  fscanf(fp,"%d",&n);
  r = (float*)malloc(sizeof(float)*3*n);
  for (int i=0; i<n; i++)
    fscanf(fp,"%f %f %f",&(r[3*i]),&(r[3*i+1]),&(r[3*i+2]));
  fclose(fp);

  float cpu1 = ((float) clock())/CLOCKS_PER_SEC;
  histogram();
  float cpu2 = ((float) clock())/CLOCKS_PER_SEC;
  printf("Execution time (s) = %le\n",cpu2-cpu1);

  free(r);
  return 0;
}
