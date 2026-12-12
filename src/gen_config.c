/*----------------------------------------------------------------------
gen_config.c: writes a particle configuration in pos.d format:
    Lx Ly Lz
    N
    x y z      (N lines, coordinates in [0,L))

Usage: gen_config <random|clustered|lattice> <N> <outfile> [seed]

All configurations use the same number density as pos.d
(16384 atoms in a 27.35962^3 box, rho ~ 0.80), so the box grows with N.

  random     uniform positions in the box (low, even bin contention)
  clustered  NCLUSTER Gaussian blobs of width SIGMA, periodic wrap
             (many short pair distances -> a few very busy bins)
  lattice    simple cubic lattice, m = ceil(N^(1/3)) sites per side;
             if N < m^3, N sites are chosen at random (random vacancies)
             (pair distances take few distinct values -> spiky histogram)
----------------------------------------------------------------------*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define RHO      (16384.0/(27.35962*27.35962*27.35962))  // pos.d density
#define NCLUSTER 8     // Number of Gaussian blobs (~1/8 of pairs fall inside a blob)
#define SIGMA    1.0   // Blob width (pos.d nearest-neighbor distance ~1.1)

static double wrap(double x,double L) {x = fmod(x,L); return x < 0 ? x+L : x;}

static double gauss(void) {  // Box-Muller standard normal
  double u1 = drand48(), u2 = drand48();
  if (u1 < 1e-300) u1 = 1e-300;
  return sqrt(-2.0*log(u1))*cos(2.0*M_PI*u2);
}

int main(int argc,char **argv) {
  if (argc < 4) {
    fprintf(stderr,"Usage: %s <random|clustered|lattice> <N> <outfile> [seed]\n",argv[0]);
    return 1;
  }
  const char *type = argv[1];
  long n = atol(argv[2]);
  long seed = argc > 4 ? atol(argv[4]) : 12345;
  if (n < 2) {fprintf(stderr,"N must be >= 2\n"); return 1;}
  srand48(seed);

  double L = cbrt(n/RHO);  // Cubic box at fixed density
  double *r = malloc(sizeof(double)*3*n);

  if (strcmp(type,"random") == 0) {
    for (long i=0; i<3*n; i++) r[i] = L*drand48();
  }
  else if (strcmp(type,"clustered") == 0) {
    double c[NCLUSTER][3];
    for (int k=0; k<NCLUSTER; k++)
      for (int a=0; a<3; a++) c[k][a] = L*drand48();
    for (long i=0; i<n; i++) {
      int k = (int)(drand48()*NCLUSTER);
      if (k == NCLUSTER) k = NCLUSTER-1;
      for (int a=0; a<3; a++) r[3*i+a] = wrap(c[k][a]+SIGMA*gauss(),L);
    }
  }
  else if (strcmp(type,"lattice") == 0) {
    long m = (long)ceil(cbrt((double)n)-1e-9);  // Sites per side
    long nsite = m*m*m;
    double a = L/m;                              // Lattice spacing
    long *site = malloc(sizeof(long)*nsite);
    for (long s=0; s<nsite; s++) site[s] = s;
    for (long s=0; s<n; s++) {                   // Partial Fisher-Yates: pick n sites
      long t = s+(long)(drand48()*(nsite-s));
      if (t >= nsite) t = nsite-1;
      long tmp = site[s]; site[s] = site[t]; site[t] = tmp;
    }
    for (long i=0; i<n; i++) {
      long s = site[i];
      r[3*i]   = a*(s%m+0.5);
      r[3*i+1] = a*((s/m)%m+0.5);
      r[3*i+2] = a*(s/(m*m)+0.5);
    }
    free(site);
  }
  else {
    fprintf(stderr,"Unknown type '%s' (use random, clustered, or lattice)\n",type);
    return 1;
  }

  FILE *fp = fopen(argv[3],"w");
  if (!fp) {perror(argv[3]); return 1;}
  fprintf(fp,"%e %e %e\n%ld\n",L,L,L,n);
  for (long i=0; i<n; i++) fprintf(fp,"%e %e %e\n",r[3*i],r[3*i+1],r[3*i+2]);
  fclose(fp);
  free(r);
  return 0;
}
