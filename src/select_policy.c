/*----------------------------------------------------------------------
select_policy.c: command-line front end for selector.h.

Usage: select_policy <posfile> <nhbin> [shmem_bytes] [nsample]
  shmem_bytes  max shared memory per block (default: A40 opt-in, 101376)
  nsample      pairs sampled for the spread estimate (default 20000)

Prints:  policy=<global|shared|twopass> spread=<value or NA> reason=<...>
CPU only: build with  gcc -O2 -o select_policy src/select_policy.c -lm
----------------------------------------------------------------------*/
#include <stdio.h>
#include <stdlib.h>
#include "selector.h"

int main(int argc,char **argv) {
  if (argc < 3) {
    fprintf(stderr,"Usage: %s <posfile> <nhbin> [shmem_bytes=%d] [nsample=%d]\n",
            argv[0],A40_SHMEM_OPTIN_BYTES,SELECT_NSAMPLE);
    return 1;
  }
  int nhbin = atoi(argv[2]);
  size_t shmem = argc > 3 ? (size_t)atol(argv[3]) : A40_SHMEM_OPTIN_BYTES;
  int nsample = argc > 4 ? atoi(argv[4]) : SELECT_NSAMPLE;
  if (nhbin < 1 || nsample < 2) {fprintf(stderr,"bad nhbin or nsample\n"); return 1;}

  if (shmem_fits(nhbin,shmem)) {  /* rule 1: no need to read positions */
    printf("policy=shared spread=NA reason=histogram_fits_in_shared_memory\n");
    return 0;
  }

  FILE *fp = fopen(argv[1],"r");
  if (!fp) {perror(argv[1]); return 1;}
  float al[3]; int n;
  if (fscanf(fp,"%f %f %f",&al[0],&al[1],&al[2]) != 3 || fscanf(fp,"%d",&n) != 1 || n < 2) {
    fprintf(stderr,"%s: bad header\n",argv[1]); return 1;
  }
  float *r = (float*)malloc(sizeof(float)*3*n);
  for (int i=0; i<n; i++)
    if (fscanf(fp,"%f %f %f",&r[3*i],&r[3*i+1],&r[3*i+2]) != 3) {
      fprintf(stderr,"%s: expected %d atoms, read %d\n",argv[1],n,i); return 1;
    }
  fclose(fp);

  double spread = estimate_spread(r,n,al,nhbin,nsample,12345ULL);
  free(r);
  if (spread < 0) {fprintf(stderr,"out of memory\n"); return 1;}
  policy_t p = select_policy(nhbin,shmem,spread);
  printf("policy=%s spread=%.4f reason=%s\n",policy_name[p],spread,
         p == POLICY_TWOPASS ? "spiky_histogram" : "even_histogram");
  return 0;
}
