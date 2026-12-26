/* Own integrator for  M dc_k/dt = gdt [ -s(t) kappa_k K c_k + M (P_k(c) - decay_k c_k) ],  k = u, v, w.
   Additive Runge-Kutta (tableau from tableau.py): diffusion and decay implicit, production explicit; adaptive or fixed steps.
   Linear systems: conjugate gradients, preconditioner = tridiagonal solves along columns + coarse plan grid (banded Cholesky). Double precision throughout. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define S 6

typedef struct { int n, nz, nc, bw; const int *ptr, *ind; const double *val, *M, *Kd, *Ko; const int *agg; const double *Mc, *Kc; double *Lc; double *T, *Q; } Sys;

static void spmv(const Sys *s, const double *D, double lam, const double *x, double *y) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < s->n; i++) { double a = 0; for (int p = s->ptr[i]; p < s->ptr[i + 1]; p++) a += s->val[p] * x[s->ind[p]]; y[i] = D[i] * x[i] + lam * a; }
}
static double dot(int n, const double *a, const double *b) {
    double r = 0;
    #pragma omp parallel for reduction(+:r) schedule(static)
    for (int i = 0; i < n; i++) r += a[i] * b[i];
    return r;
}
/* factor the preconditioner of D + lam K; D = M * shift */
static void factor(Sys *s, const double *D, double lam, double shift, int coarse) {
    int nz = s->nz, cols = s->n / nz;
    #pragma omp parallel for schedule(static)
    for (int c = 0; c < cols; c++) {
        int a = c * nz;
        s->T[a] = D[a] + lam * s->Kd[a];
        for (int k = 1; k < nz; k++) { double o = lam * s->Ko[a + k]; s->Q[a + k] = o / s->T[a + k - 1]; s->T[a + k] = D[a + k] + lam * s->Kd[a + k] - o * s->Q[a + k]; }
    }
    if (!coarse) return;
    int w = s->bw + 1;                                              /* row i: L[i*w + bw - (i-j)] for j = i-bw..i */
    for (int i = 0; i < s->nc; i++) {
        double *Li = s->Lc + (size_t)i * w;
        int lo = i - s->bw < 0 ? 0 : i - s->bw;
        for (int j = lo; j <= i; j++) {
            double a = lam * s->Kc[(size_t)i * w + s->bw - (i - j)] + (i == j ? s->Mc[i] * shift : 0);
            const double *Lj = s->Lc + (size_t)j * w;
            int k0 = j - s->bw < lo ? lo : j - s->bw;
            const double *pi = Li + s->bw - i, *pj = Lj + s->bw - j;
            for (int k = k0; k < j; k++) a -= pi[k] * pj[k];
            Li[s->bw - (i - j)] = i == j ? 1 / sqrt(a) : a * Lj[s->bw];     /* diagonal stored inverted */
        }
    }
}
static void precondition(Sys *s, const double *r, double *z, int coarse, double *g) {
    int nz = s->nz, cols = s->n / nz;
    #pragma omp parallel for schedule(static)
    for (int c = 0; c < cols; c++) {
        int a = c * nz;
        z[a] = r[a];
        for (int k = 1; k < nz; k++) z[a + k] = r[a + k] - s->Q[a + k] * z[a + k - 1];
        z[a + nz - 1] /= s->T[a + nz - 1];
        for (int k = nz - 2; k >= 0; k--) z[a + k] = z[a + k] / s->T[a + k] - s->Q[a + k + 1] * z[a + k + 1];
    }
    if (!coarse) return;
    memset(g, 0, s->nc * sizeof(double));
    for (int c = 0; c < cols; c++) { double a = 0; for (int k = 0; k < nz; k++) a += r[c * nz + k]; g[s->agg[c]] += a; }
    int w = s->bw + 1;
    for (int i = 0; i < s->nc; i++) {
        const double *p = s->Lc + (size_t)i * w + s->bw - i; double a = g[i];
        for (int k = i - s->bw < 0 ? 0 : i - s->bw; k < i; k++) a -= p[k] * g[k];
        g[i] = a * p[i];
    }
    for (int i = s->nc - 1; i >= 0; i--) {
        const double *p = s->Lc + (size_t)i * w + s->bw - i; double a = g[i] *= p[i];
        for (int k = i - s->bw < 0 ? 0 : i - s->bw; k < i; k++) g[k] -= p[k] * a;
    }
    #pragma omp parallel for schedule(static)
    for (int c = 0; c < cols; c++) for (int k = 0; k < nz; k++) z[c * nz + k] += g[s->agg[c]];
}
/* solve (D + lam K) x = b, x holds the first guess; returns iterations */
static int solve(Sys *s, const double *D, double lam, double shift, const double *b, double *x, double tol, double **w, double *g, int coarse) {
    int n = s->n, it; double *r = w[0], *z = w[1], *p = w[2], *q = w[3], rz = 0, bb = 0;
    factor(s, D, lam, shift, coarse);
    spmv(s, D, lam, x, q);
    #pragma omp parallel for reduction(+:bb) schedule(static)
    for (int i = 0; i < n; i++) { r[i] = b[i] - q[i]; bb += b[i] * b[i] / s->M[i]; }
    for (it = 0; it < 2000; it++) {
        double rr = 0;
        #pragma omp parallel for reduction(+:rr) schedule(static)
        for (int i = 0; i < n; i++) rr += r[i] * r[i] / s->M[i];
        if (rr <= tol * tol * bb) break;
        precondition(s, r, z, coarse, g);
        double old = rz; rz = dot(n, r, z); double beta = it ? rz / old : 0;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) p[i] = it ? z[i] + beta * p[i] : z[i];      /* p is uninitialised memory in the first round */
        spmv(s, D, lam, p, q);
        double a = rz / dot(n, p, q);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) { x[i] += a * p[i]; r[i] -= a * q[i]; }
    }
    return it;
}
static double clip(double x, double hi) { return x < 0 ? 0 : x > hi ? hi : x; }

/* par: gdt, g0, g1, g2, t_final(for s), cu,cv,cw, c1..c9, maxF,maxG,maxH, kappa_u,kappa_v,kappa_w  (kappa = sigma D / l^2)
   fixed > 0: number of equal steps; otherwise adaptive with tolerance `tol` (rms error per step, concentration units), first step h0, longest step hmax.
   stats: steps, rejected, iterations(w), iterations(u+v) */
int integrate(int n, int nz, const int *ptr, const int *ind, const double *val, const double *M, const double *Kd, const double *Ko,
              int nc, int bw, const int *agg, const double *Mc, const double *Kc,
              const double *par, const double *AE, const double *AI, const double *bb, const double *bh, const double *cc,
              double t0, double t1, double *c, double tol, double h0, double hmax, int fixed, double lintol, double *stats, int maxsteps) {
    Sys s = {n, nz, nc, bw, ptr, ind, val, M, Kd, Ko, agg, Mc, Kc, malloc(sizeof(double) * (size_t)nc * (bw + 1)), malloc(sizeof(double) * n), malloc(sizeof(double) * n)};
    const double g = par[0], g0 = par[1], g1 = par[2], g2 = par[3], tf = par[4], *decay = par + 5, *k = par + 8, *top = par + 17, *kappa = par + 20;
    double *FE[S][3], *FI[S][3], *X[3], *w[4], *b = malloc(sizeof(double) * n), *D = malloc(sizeof(double) * n), *gc = malloc(sizeof(double) * (nc + 1)), *rhs = malloc(sizeof(double) * n);
    for (int i = 0; i < S; i++) for (int a = 0; a < 3; a++) { FE[i][a] = malloc(sizeof(double) * n); FI[i][a] = malloc(sizeof(double) * n); }
    for (int a = 0; a < 3; a++) X[a] = malloc(sizeof(double) * n);
    for (int a = 0; a < 4; a++) w[a] = malloc(sizeof(double) * n);
    const double gamma = AI[S * S - 1];
    #define SIZE(t) (g0 / (exp(-g1 * ((t) - g2)) + 1))
    double t = t0, h = fixed > 0 ? (t1 - t0) / fixed : h0, total = 0;
    for (int i = 0; i < n; i++) total += M[i];
    memset(stats, 0, 8 * sizeof(double));
    int done = 0, count = 0;
    while (!done && count < maxsteps) {
        if (fixed <= 0 && t + h > t1 - 1e-9) h = t1 - t;
        for (int i = 0; i < S; i++) {
            double ti = t + cc[i] * h, ratio = SIZE(tf) / SIZE(ti), growth = ratio * ratio;
            if (i == 0) {
                memset(D, 0, sizeof(double) * n);
                for (int a = 0; a < 3; a++) {
                    memcpy(X[a], c + (size_t)a * n, sizeof(double) * n);
                    spmv(&s, D, 1.0, X[a], b);
                    #pragma omp parallel for schedule(static)
                    for (int m = 0; m < n; m++) FI[0][a][m] = g * (-growth * kappa[a] * b[m] / M[m] - decay[a] * X[a][m]);
                }
            } else {
                for (int a = 0; a < 3; a++) {
                    double shift = 1 + gamma * h * g * decay[a], lam = gamma * h * g * growth * kappa[a];
                    #pragma omp parallel for schedule(static)
                    for (int m = 0; m < n; m++) {
                        double y = c[(size_t)a * n + m];
                        for (int j = 0; j < i; j++) y += h * (AE[i * S + j] * FE[j][a][m] + AI[i * S + j] * FI[j][a][m]);
                        rhs[m] = y; b[m] = M[m] * y; D[m] = M[m] * shift;
                    }
                    stats[a == 2 ? 2 : 3] += solve(&s, D, lam, shift, b, X[a], lintol, w, gc, a == 2 && nc > 0);
                    #pragma omp parallel for schedule(static)
                    for (int m = 0; m < n; m++) FI[i][a][m] = (X[a][m] - rhs[m]) / (gamma * h);
                }
            }
            #pragma omp parallel for schedule(static)
            for (int m = 0; m < n; m++) {
                double u = X[0][m], v = X[1][m], q = X[2][m];
                FE[i][0][m] = g * clip(k[0] * v + k[1] * q + k[2], top[0]);
                FE[i][1][m] = g * clip(k[3] * u + k[4] * q + k[5], top[1]);
                FE[i][2][m] = g * clip(k[6] * u + k[7] * v + k[8], top[2]);
            }
        }
        double worst = 0;
        for (int a = 0; a < 3; a++) {
            double e2 = 0;
            #pragma omp parallel for reduction(+:e2) schedule(static)
            for (int m = 0; m < n; m++) { double e = 0; for (int j = 0; j < S; j++) e += (bb[j] - bh[j]) * (FE[j][a][m] + FI[j][a][m]); e2 += M[m] * e * e; }
            e2 = h * sqrt(e2 / total); if (e2 > worst) worst = e2;
        }
        if (fixed <= 0 && worst > tol && h > 1e-9) { h *= fmax(0.2, 0.9 * pow(tol / worst, 0.25)); stats[1]++; continue; }
        for (int a = 0; a < 3; a++) {
            #pragma omp parallel for schedule(static)
            for (int m = 0; m < n; m++) { double e = 0; for (int j = 0; j < S; j++) e += bb[j] * (FE[j][a][m] + FI[j][a][m]); c[(size_t)a * n + m] += h * e; }
        }
        t += h; count++;
        if (fixed > 0) done = count == fixed;
        else { done = t >= t1 - 1e-9; h = fmin(hmax, h * fmin(3.0, 0.9 * pow(tol / fmax(worst, 1e-300), 0.25))); }
    }
    stats[0] = count; stats[4] = t; stats[5] = h;
    for (int i = 0; i < S; i++) for (int a = 0; a < 3; a++) { free(FE[i][a]); free(FI[i][a]); }
    for (int a = 0; a < 3; a++) free(X[a]);
    for (int a = 0; a < 4; a++) free(w[a]);
    free(b); free(D); free(gc); free(rhs); free(s.Lc); free(s.T); free(s.Q);
    return done ? 0 : 1;
}
