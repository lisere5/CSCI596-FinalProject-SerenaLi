/*----------------------------------------------------------------------
pdf_mpi.cu: multi-GPU pair-distribution histogram, MPI + OpenMP + CUDA.

Layout (as recommended in the course's "Hybrid MPI+OpenMP+CUDA" notes,
same as pi3.cu): one MPI rank per node; each rank spawns one OpenMP
thread per GPU; each OpenMP thread drives its own GPU.

Usage: mpirun -bind-to none -n <nodes> ./pdf_mpi <posfile> <nhbin> <gpus_per_node> [nrep=5] [dumpfile]
       ./pdf_mpi --header          (prints the CSV header)

Work split: the W = nodes x gpus_per_node GPUs ("workers") each take a
contiguous range of rows i, chosen so every worker gets the same number
of pairs (i,j), i<j. (Row i holds N-1-i pairs, so equal row ranges would
give the first worker most of the work.) Inside a GPU, rows and columns
j in (i0, N) are tiled over the same 8x8 grid of 16x16-thread blocks
as the single-GPU code.

Policy: chosen per run by the selector (selector.h): shared memory if
the histogram fits (A40: <= ~25K bins), else two-pass or global atomics
by the sampled spread.

Combining: each OpenMP thread copies its GPU's histogram into its own
host array (data privatization, no race); the rank sums them; then
MPI_Reduce sums the ranks' histograms onto rank 0.

Counters: 32-bit inside a block, 64-bit per GPU / after reduction, so N
can exceed 92K. Rank 0 checks that the total equals N(N-1)/2, prints one
CSV row, and optionally writes the raw counts (dumpfile) so runs with
different GPU counts can be compared bin for bin.

Timing per repetition (1 warm-up + nrep, medians reported):
  compute_ms  barrier -> all GPUs of all ranks done and copied back (max over ranks)
  combine_ms  OpenMP-thread sum + MPI_Reduce                         (max over ranks)
  kernel_min/max_ms  per-GPU kernel time (CUDA events), min and max over
                     all GPUs -> shows load balance
Compile (course recipe, after: module purge; module load usc; module load cuda):
  nvcc -O2 -Xcompiler -fopenmp src/pdf_mpi.cu -o pdf_mpi -I${OPENMPI_ROOT}/include -L${OPENMPI_ROOT}/lib -lmpi -lgomp
----------------------------------------------------------------------*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mpi.h>
#include <omp.h>
#include <cuda.h>
#include "selector.h"

#define GRID_X  8
#define GRID_Y  8
#define BLOCK_X 16
#define BLOCK_Y 16
#define NBLOCKS (GRID_X*GRID_Y)
#define MAX_GPN 8

typedef unsigned long long ull;

__constant__ float DALTH[3];
__constant__ int   DN;
__constant__ float DDRH;
__constant__ int   DNHBIN;

__device__ float d_SignR(float v,float x) {if (x > 0) return v; else return -v;}

__device__ __forceinline__ int pair_bin(const float *r,int i,int j) {
  float rij = 0.0;
  for (int a=0; a<3; a++) {
    float dr = r[3*i+a]-r[3*j+a];
    dr = dr-d_SignR(DALTH[a],dr-DALTH[a])-d_SignR(DALTH[a],dr+DALTH[a]);
    rij += dr*dr;
  }
  int ih = sqrt(rij)/DDRH;
  return ih < DNHBIN ? ih : DNHBIN-1;
}

/* This worker's rows [i0,i1) and columns [jlo,N), split over the grid.
   Each thread starts its j loop at the first j > i in its own stride,
   so it never visits pairs with j <= i. */
#define TILE_LOOP(BODY)                                                         \
  int ni = i1-i0, nj = DN-jlo;                                                  \
  int iBegin = i0+(ni/gridDim.x)*blockIdx.x;                                    \
  int iEnd   = (blockIdx.x == gridDim.x-1) ? i1 : i0+(ni/gridDim.x)*(blockIdx.x+1); \
  int jBegin = jlo+(nj/gridDim.y)*blockIdx.y;                                   \
  int jEnd   = (blockIdx.y == gridDim.y-1) ? DN : jlo+(nj/gridDim.y)*(blockIdx.y+1); \
  for (int i=iBegin+threadIdx.x; i<iEnd; i+=blockDim.x) {                       \
    int j = jBegin+threadIdx.y;                                                 \
    if (j <= i) j += ((i-j)/blockDim.y+1)*blockDim.y;                           \
    for (; j<jEnd; j+=blockDim.y) { BODY }                                      \
  }

__global__ void k_global(const float *r,ull *nhis,int i0,int i1,int jlo) {
  TILE_LOOP( atomicAdd(&nhis[pair_bin(r,i,j)],1ULL); )
}

__global__ void k_shared(const float *r,ull *nhis,int i0,int i1,int jlo) {
  extern __shared__ unsigned int shist[];
  int tid = threadIdx.y*blockDim.x+threadIdx.x, nthreads = blockDim.x*blockDim.y;
  for (int ih=tid; ih<DNHBIN; ih+=nthreads) shist[ih] = 0;
  __syncthreads();
  TILE_LOOP( atomicAdd(&shist[pair_bin(r,i,j)],1u); )
  __syncthreads();
  for (int ih=tid; ih<DNHBIN; ih+=nthreads)
    if (shist[ih] > 0) atomicAdd(&nhis[ih],(ull)shist[ih]);
}

__global__ void k_partial(const float *r,unsigned int *partial,int i0,int i1,int jlo) {
  unsigned int *myhist = partial+(size_t)(blockIdx.y*gridDim.x+blockIdx.x)*DNHBIN;
  TILE_LOOP( atomicAdd(&myhist[pair_bin(r,i,j)],1u); )
}

__global__ void k_reduce(const unsigned int *partial,int nblocks,ull *nhis) {
  int ih = blockIdx.x*blockDim.x+threadIdx.x;
  if (ih >= DNHBIN) return;
  ull sum = 0;
  for (int b=0; b<nblocks; b++) sum += partial[(size_t)b*DNHBIN+ih];
  nhis[ih] = sum;
}

/*--------------------------------------------------------------------*/

#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  fprintf(stderr,"CUDA error %s at %s:%d\n",cudaGetErrorString(e),__FILE__,__LINE__); \
  MPI_Abort(MPI_COMM_WORLD,1);} } while (0)

/* Number of pairs (i,j), i<j, with i < row: rows 0..row-1 */
static ull pairs_before(ull n,ull row) {return row*(n-1)-row*(row-1)/2;}

/* First row of worker w out of W, so that every worker gets ~equal pairs */
static int row_start(int n,int w,int W) {
  if (w <= 0) return 0;
  if (w >= W) return n;
  long double target = (long double)pairs_before(n,n)*w/W;
  ull lo = 0, hi = n;  /* smallest row with pairs_before(row) >= target */
  while (lo < hi) {
    ull mid = (lo+hi)/2;
    if ((long double)pairs_before(n,mid) < target) lo = mid+1; else hi = mid;
  }
  return (int)lo;
}

static int cmp_double(const void *a,const void *b) {
  double x = *(const double*)a, y = *(const double*)b;
  return (x > y)-(x < y);
}
static double median(double *v,int n) {
  qsort(v,n,sizeof(double),cmp_double);
  return (n%2) ? v[n/2] : 0.5*(v[n/2-1]+v[n/2]);
}

int main(int argc,char **argv) {
  const char *header = "N,NHBIN,nodes,gpus_per_node,gpus,policy,step_ms,compute_ms,combine_ms,"
                       "kernel_min_ms,kernel_max_ms,nrep,pairs_ok,gpu";
  if (argc > 1 && strcmp(argv[1],"--header") == 0) {printf("%s\n",header); return 0;}

  int myid, nproc;
  MPI_Init(&argc,&argv);
  MPI_Comm_rank(MPI_COMM_WORLD,&myid);
  MPI_Comm_size(MPI_COMM_WORLD,&nproc);

  if (argc < 4) {
    if (myid == 0) fprintf(stderr,"Usage: %s <posfile> <nhbin> <gpus_per_node> [nrep=5] [dumpfile]\n",argv[0]);
    MPI_Finalize(); return 1;
  }
  const char *posfile = argv[1];
  int nhbin = atoi(argv[2]);
  int gpn   = atoi(argv[3]);
  int nrep  = argc > 4 ? atoi(argv[4]) : 5;
  const char *dumpfile = argc > 5 ? argv[5] : NULL;

  int ndev = 0;
  CUDA_CHECK(cudaGetDeviceCount(&ndev));
  if (gpn < 1 || gpn > MAX_GPN || gpn > ndev || nhbin < 1 || nrep < 1) {
    fprintf(stderr,"rank %d: need 1 <= gpus_per_node <= %d (this node has %d GPUs), nhbin >= 1, nrep >= 1\n",
            myid,ndev < MAX_GPN ? ndev : MAX_GPN,ndev);
    MPI_Abort(MPI_COMM_WORLD,1);
  }

  /* Every rank reads the positions: every GPU needs all atoms for its j range */
  float al[3]; int n;
  FILE *fp = fopen(posfile,"r");
  if (!fp) {perror(posfile); MPI_Abort(MPI_COMM_WORLD,1);}
  if (fscanf(fp,"%f %f %f",&al[0],&al[1],&al[2]) != 3 || fscanf(fp,"%d",&n) != 1 || n < 2) {
    fprintf(stderr,"%s: bad header\n",posfile); MPI_Abort(MPI_COMM_WORLD,1);
  }
  float *r = (float*)malloc(sizeof(float)*3*(size_t)n);
  for (int i=0; i<n; i++)
    if (fscanf(fp,"%f %f %f",&r[3*i],&r[3*i+1],&r[3*i+2]) != 3) {
      fprintf(stderr,"%s: expected %d atoms, read %d\n",posfile,n,i); MPI_Abort(MPI_COMM_WORLD,1);
    }
  fclose(fp);

  float alth[3];
  for (int a=0; a<3; a++) alth[a] = 0.5f*al[a];
  float rhmax = sqrtf(alth[0]*alth[0]+alth[1]*alth[1]+alth[2]*alth[2]);
  float drh = rhmax/nhbin;

  /* Policy: the selector (same decision on every rank: deterministic sample) */
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop,0));
  size_t hist32 = sizeof(unsigned int)*nhbin, hist64 = sizeof(ull)*nhbin;
  double spread = shmem_fits(nhbin,prop.sharedMemPerBlockOptin)
                ? -1 : estimate_spread(r,n,al,nhbin,SELECT_NSAMPLE,12345ULL);
  policy_t pol = select_policy(nhbin,prop.sharedMemPerBlockOptin,spread);

  /* Rows for each of this rank's GPUs */
  int W = nproc*gpn;
  int i0[MAX_GPN], i1[MAX_GPN];
  for (int g=0; g<gpn; g++) {
    i0[g] = row_start(n,myid*gpn+g,W);
    i1[g] = row_start(n,myid*gpn+g+1,W);
  }
  /* 32-bit block counters must not overflow: largest block tile, all pairs in one bin */
  {
    double maxtile = (double)(n/GRID_X+n%GRID_X+1)*(n/GRID_Y+n%GRID_Y+1);
    if (maxtile >= 4294967296.0) {
      if (myid == 0) fprintf(stderr,"N=%d too large for 32-bit per-block counters\n",n);
      MPI_Abort(MPI_COMM_WORLD,1);
    }
  }

  /* Per-GPU device buffers, set up once by each OpenMP thread */
  float *dev_r[MAX_GPN]; ull *dev_hist[MAX_GPN]; unsigned int *dev_partial[MAX_GPN];
  ull *hh[MAX_GPN];                         /* privatized host histograms, one per thread */
  double kms[MAX_GPN];                      /* this rep's kernel time per GPU */
  cudaEvent_t ev0[MAX_GPN], ev1[MAX_GPN];
  dim3 grid(GRID_X,GRID_Y,1), block(BLOCK_X,BLOCK_Y,1);
  int reduce_threads = 256, reduce_blocks = (nhbin+reduce_threads-1)/reduce_threads;

  omp_set_num_threads(gpn);
  #pragma omp parallel
  {
    int mpid = omp_get_thread_num();
    CUDA_CHECK(cudaSetDevice(mpid));
    CUDA_CHECK(cudaMalloc((void**)&dev_r[mpid],sizeof(float)*3*(size_t)n));
    CUDA_CHECK(cudaMalloc((void**)&dev_hist[mpid],hist64));
    CUDA_CHECK(cudaMalloc((void**)&dev_partial[mpid],pol == POLICY_TWOPASS ? hist32*NBLOCKS : 4));
    CUDA_CHECK(cudaMemcpy(dev_r[mpid],r,sizeof(float)*3*(size_t)n,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpyToSymbol(DALTH,alth,sizeof(float)*3));
    CUDA_CHECK(cudaMemcpyToSymbol(DN,&n,sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(DDRH,&drh,sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(DNHBIN,&nhbin,sizeof(int)));
    if (pol == POLICY_SHARED && hist32 > prop.sharedMemPerBlock)
      CUDA_CHECK(cudaFuncSetAttribute(k_shared,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)hist32));
    CUDA_CHECK(cudaEventCreate(&ev0[mpid])); CUDA_CHECK(cudaEventCreate(&ev1[mpid]));
    hh[mpid] = (ull*)malloc(hist64);
  }

  ull *hrank = (ull*)malloc(hist64), *htot = (ull*)malloc(hist64);
  double *t_compute = (double*)malloc(sizeof(double)*nrep), *t_combine = (double*)malloc(sizeof(double)*nrep);
  double *t_kmin = (double*)malloc(sizeof(double)*nrep), *t_kmax = (double*)malloc(sizeof(double)*nrep);
  double *t_step = (double*)malloc(sizeof(double)*nrep);

  /* GPU model of every rank, so a mixed-GPU run is visible in the CSV */
  char myname[256], gpus[1024] = "";
  snprintf(myname,sizeof(myname),"%s",prop.name);
  char *allnames = (char*)malloc(sizeof(myname)*nproc);
  MPI_Gather(myname,sizeof(myname),MPI_CHAR,allnames,sizeof(myname),MPI_CHAR,0,MPI_COMM_WORLD);
  if (myid == 0)
    for (int p=0; p<nproc; p++) {
      const char *nm = allnames+p*sizeof(myname);
      int seen = 0;
      for (int q=0; q<p; q++) if (!strcmp(nm,allnames+q*sizeof(myname))) seen = 1;
      if (!seen) {
        if (gpus[0]) strncat(gpus,"+",sizeof(gpus)-strlen(gpus)-1);
        strncat(gpus,nm,sizeof(gpus)-strlen(gpus)-1);
      }
    }

  for (int rep=0; rep<=nrep; rep++) {        /* rep 0 is the untimed warm-up */
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    #pragma omp parallel
    {
      int mpid = omp_get_thread_num();
      int jlo = i0[mpid]+1;
      CUDA_CHECK(cudaSetDevice(mpid));
      CUDA_CHECK(cudaEventRecord(ev0[mpid]));
      if (pol == POLICY_TWOPASS) {
        cudaMemsetAsync(dev_partial[mpid],0,hist32*NBLOCKS);
        k_partial<<<grid,block>>>(dev_r[mpid],dev_partial[mpid],i0[mpid],i1[mpid],jlo);
        k_reduce<<<reduce_blocks,reduce_threads>>>(dev_partial[mpid],NBLOCKS,dev_hist[mpid]);
      } else {
        cudaMemsetAsync(dev_hist[mpid],0,hist64);
        if (pol == POLICY_SHARED)
          k_shared<<<grid,block,hist32>>>(dev_r[mpid],dev_hist[mpid],i0[mpid],i1[mpid],jlo);
        else
          k_global<<<grid,block>>>(dev_r[mpid],dev_hist[mpid],i0[mpid],i1[mpid],jlo);
      }
      CUDA_CHECK(cudaEventRecord(ev1[mpid]));
      CUDA_CHECK(cudaEventSynchronize(ev1[mpid]));
      CUDA_CHECK(cudaGetLastError());
      float ms; CUDA_CHECK(cudaEventElapsedTime(&ms,ev0[mpid],ev1[mpid]));
      kms[mpid] = ms;
      CUDA_CHECK(cudaMemcpy(hh[mpid],dev_hist[mpid],hist64,cudaMemcpyDeviceToHost));
    }
    double t1 = MPI_Wtime();
    /* Sum this rank's per-thread histograms, then across ranks */
    for (int ih=0; ih<nhbin; ih++) {
      ull s = 0;
      for (int g=0; g<gpn; g++) s += hh[g][ih];
      hrank[ih] = s;
    }
    MPI_Reduce(hrank,htot,nhbin,MPI_UNSIGNED_LONG_LONG,MPI_SUM,0,MPI_COMM_WORLD);
    double t2 = MPI_Wtime();

    /* compute = slowest rank's GPU work; step = slowest rank's whole step. Their
       difference is the real cost of combining. (t2-t1 alone is wrong across nodes:
       rank 0 sits in MPI_Reduce waiting for a slower rank, which counts that wait
       twice.) */
    double local[4] = {t1-t0, t2-t0, 1e30, 0}, gmax[2], gkmin, gkmax;
    for (int g=0; g<gpn; g++) {
      if (kms[g] < local[2]) local[2] = kms[g];
      if (kms[g] > local[3]) local[3] = kms[g];
    }
    MPI_Reduce(local,gmax,2,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
    MPI_Reduce(&local[2],&gkmin,1,MPI_DOUBLE,MPI_MIN,0,MPI_COMM_WORLD);
    MPI_Reduce(&local[3],&gkmax,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
    if (rep > 0 && myid == 0) {
      t_compute[rep-1] = 1e3*gmax[0];
      t_step[rep-1] = 1e3*gmax[1];
      t_combine[rep-1] = 1e3*(gmax[1]-gmax[0]);
      t_kmin[rep-1] = gkmin;
      t_kmax[rep-1] = gkmax;
    }
  }

  /* Report which GPU each OpenMP thread used (as in pi3.cu) */
  #pragma omp parallel
  {
    int mpid = omp_get_thread_num(), dev_used;
    cudaSetDevice(mpid);
    cudaGetDevice(&dev_used);
    fprintf(stderr,"myid = %d; mpid = %d: device used = %d; rows [%d,%d)\n",
            myid,mpid,dev_used,i0[mpid],i1[mpid]);
  }

  if (myid == 0) {
    ull total = 0;
    for (int ih=0; ih<nhbin; ih++) total += htot[ih];
    ull expect = (ull)n*(ull)(n-1)/2;
    printf("%d,%d,%d,%d,%d,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%d,%s,\"%s\"\n",
           n,nhbin,nproc,gpn,W,policy_name[pol],median(t_step,nrep),median(t_compute,nrep),
           median(t_combine,nrep),median(t_kmin,nrep),median(t_kmax,nrep),nrep,
           total == expect ? "yes" : "NO",gpus);
    if (total != expect)
      fprintf(stderr,"pair count %llu != N(N-1)/2 = %llu\n",total,expect);
    if (dumpfile) {
      FILE *fd = fopen(dumpfile,"w");
      if (fd) {
        for (int ih=0; ih<nhbin; ih++) fprintf(fd,"%llu\n",htot[ih]);
        fclose(fd);
      } else perror(dumpfile);
    }
  }

  #pragma omp parallel
  {
    int mpid = omp_get_thread_num();
    cudaSetDevice(mpid);
    cudaFree(dev_r[mpid]); cudaFree(dev_hist[mpid]); cudaFree(dev_partial[mpid]);
    free(hh[mpid]);
  }
  free(r); free(hrank); free(htot);
  free(t_compute); free(t_combine); free(t_kmin); free(t_kmax); free(t_step); free(allnames);
  MPI_Finalize();
  return 0;
}
