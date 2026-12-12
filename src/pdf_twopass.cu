/*----------------------------------------------------------------------
pdf_twopass.cu: pair distribution function on the GPU in two passes.

Pass 1: each block accumulates into its own private slice of a
        partial-histogram array in global memory. Blocks never touch
        each other's slices, so there is no contention between blocks
        (atomics only arbitrate among a block's own threads).
        Shared memory is not used, so NHBIN is not limited by it.
Pass 2: a separate reduction kernel sums the per-block slices into
        the final histogram, one thread per bin, with no atomics.

Same input (pos.d), pair decomposition, and launch shape as
pdf_global.cu, so timings are directly comparable.
Output: pdf_twopass.d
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

/* Pass 1: block b writes only to partial[b*NHBIN .. b*NHBIN+NHBIN-1] */
__global__ void gpu_histogram_partial_kernel(float *r,unsigned int *partial) {
    int bid = blockIdx.y*gridDim.x+blockIdx.x;      // Flat block ID
    unsigned int *myhist = partial+(size_t)bid*NHBIN; // This block's slice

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
                atomicAdd(&myhist[ih],1u);      // Contended only within this block
            }
        }
    }
}

/* Pass 2: thread ih sums bin ih over all block slices.
   Adjacent threads read adjacent bins, so loads are coalesced. */
__global__ void gpu_reduce_kernel(unsigned int *partial,int nblocks,unsigned long long *nhis) {
    int ih = blockIdx.x*blockDim.x+threadIdx.x;
    if (ih >= NHBIN) return;
    unsigned long long sum = 0;
    for (int b=0; b<nblocks; b++) sum += partial[(size_t)b*NHBIN+ih];
    nhis[ih] = sum;
}

/*--------------------------------------------------------------------*/
void histogram() {
/*--------------------------------------------------------------------*/
  float alth[3];
  unsigned long long *nhis;      // Histogram (host)
  float *dev_r;                  // Atomic positions (device)
  unsigned int *dev_partial;     // Per-block partial histograms (device)
  unsigned long long *dev_nhis;  // Final histogram (device)

  for (int a=0; a<3; a++) alth[a] = 0.5*al[a];
  float rhmax = sqrt(alth[0]*alth[0]+alth[1]*alth[1]+alth[2]*alth[2]);
  float drh = rhmax/NHBIN;

  dim3 numBlocks(8,8,1);
  dim3 threads_per_block(16,16,1);
  int nblocks = numBlocks.x*numBlocks.y;
  size_t partial_size = (size_t)nblocks*NHBIN*sizeof(unsigned int);

  nhis = (unsigned long long*)malloc(sizeof(unsigned long long)*NHBIN);
  cudaMalloc((void**)&dev_r,sizeof(float)*3*n);
  cudaMalloc((void**)&dev_partial,partial_size);
  cudaMalloc((void**)&dev_nhis,sizeof(unsigned long long)*NHBIN);
  cudaMemcpy(dev_r,r,3*n*sizeof(float),cudaMemcpyHostToDevice);
  cudaMemset(dev_partial,0,partial_size);

  cudaMemcpyToSymbol(DALTH,alth,sizeof(float)*3,0,cudaMemcpyHostToDevice);
  cudaMemcpyToSymbol(DN,&n,sizeof(int),0,cudaMemcpyHostToDevice);
  cudaMemcpyToSymbol(DDRH,&drh,sizeof(float),0,cudaMemcpyHostToDevice);

  /* Time both passes together with CUDA events (pass 2 is part of the cost) */
  int reduce_threads = 256;
  int reduce_blocks = (NHBIN+reduce_threads-1)/reduce_threads;
  cudaEvent_t start,stop;
  cudaEventCreate(&start); cudaEventCreate(&stop);
  cudaEventRecord(start);
  gpu_histogram_partial_kernel<<<numBlocks,threads_per_block>>>(dev_r,dev_partial);
  gpu_reduce_kernel<<<reduce_blocks,reduce_threads>>>(dev_partial,nblocks,dev_nhis);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms;
  cudaEventElapsedTime(&ms,start,stop);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {fprintf(stderr,"CUDA error: %s\n",cudaGetErrorString(err)); exit(1);}
  printf("Kernel time (s) = %le\n",ms/1000.0);

  cudaMemcpy(nhis,dev_nhis,NHBIN*sizeof(unsigned long long),cudaMemcpyDeviceToHost);
  cudaFree(dev_r);
  cudaFree(dev_partial);
  cudaFree(dev_nhis);

  float density = n/(al[0]*al[1]*al[2]);
  fp = fopen("pdf_twopass.d","w");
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
