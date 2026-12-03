/*
 * validate.c - correctness checks: ./validate <threads> <particles> [seed]
 *
 *  1. Barnes-Hut vs direct O(N^2) sum over a sweep of theta. At theta = 0 no
 *     cell is ever approximated, so the only difference is summation order
 *     (~1e-16 relative). Error must grow as theta grows.
 *  2. Thread-count determinism: 1 thread and <threads> threads must give
 *     bitwise-identical accelerations.
 *  3. Edge cases from the original code: coincident particles (used to recurse
 *     forever) and a particle far outside the initial box (used to be dropped).
 *  4. Energy drift of the leapfrog integrator (informational).
 */
#include "nbody.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

static void check(int ok, const char *what)
{
    printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) failures++;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Global RMS relative error: sqrt(sum |a - ref|^2 / sum |ref|^2).
 * Optionally the median and 99th percentile of per-particle |a - ref| / |ref|
 * (the maximum is not useful: particles near the disk center feel ~zero net force). */
static double rms_error(const Vec2 *a, const Vec2 *ref, int n, double *p50, double *p99)
{
    double num = 0.0, den = 0.0;
    double *rel = (p50 || p99) ? (double *)malloc((size_t)n * sizeof *rel) : NULL;
    for (int i = 0; i < n; i++) {
        double dx = a[i].x - ref[i].x, dy = a[i].y - ref[i].y;
        double e2 = dx * dx + dy * dy;
        double r2 = ref[i].x * ref[i].x + ref[i].y * ref[i].y;
        num += e2;
        den += r2;
        if (rel) rel[i] = (r2 > 0.0) ? sqrt(e2 / r2) : 0.0;
    }
    if (rel) {
        qsort(rel, (size_t)n, sizeof *rel, cmp_double);
        if (p50) *p50 = rel[n / 2];
        if (p99) *p99 = rel[(int)(0.99 * (n - 1))];
        free(rel);
    }
    return sqrt(num / den);
}

static int all_finite(const Vec2 *a, int n)
{
    for (int i = 0; i < n; i++)
        if (!isfinite(a[i].x) || !isfinite(a[i].y)) return 0;
    return 1;
}

/* Build a tree for p and compare theta = 0 against the direct sum. */
static double theta0_error(const Particle *p, int n, int threads, Tree *t, Vec2 *bh, Vec2 *ref)
{
    tree_build(t, p, n);
    accel_bh(t, p, n, NULL, 0.0, SOFTENING, bh, threads);
    accel_direct(p, n, SOFTENING, ref, threads);
    if (!all_finite(bh, n)) return INFINITY;
    return rms_error(bh, ref, n, NULL, NULL);
}

static void energy_drift(int n, double t_end, double theta, int threads, uint64_t seed)
{
    const int steps = (int)(t_end / DT + 0.5);
    Particle *p = (Particle *)malloc((size_t)n * sizeof *p);
    Vec2 *acc = (Vec2 *)malloc((size_t)n * sizeof *acc);
    Tree t;
    tree_init(&t);
    init_disk(p, n, seed);

    tree_build(&t, p, n);
    accel_bh(&t, p, n, NULL, theta, SOFTENING, acc, threads);
    const double e0 = total_energy(p, n, SOFTENING, threads);
    double worst = 0.0;
    for (int s = 1; s <= steps; s++) {
        kick(p, acc, n, 0.5 * DT, threads);
        drift(p, n, DT, threads);
        tree_build(&t, p, n);
        accel_bh(&t, p, n, NULL, theta, SOFTENING, acc, threads);
        kick(p, acc, n, 0.5 * DT, threads);
        if (s % 25 == 0 || s == steps) {
            double rel = fabs((total_energy(p, n, SOFTENING, threads) - e0) / e0);
            if (rel > worst) worst = rel;
        }
    }
    printf("  theta=%.2f  N=%d  %d steps (t=%g):  max |dE/E0| = %.3e\n",
           theta, n, steps, steps * (double)DT, worst);
    check(isfinite(worst), "energy stays finite");

    tree_free(&t);
    free(acc);
    free(p);
}

int main(int argc, char *argv[])
{
    if (argc < 3 || argc > 4) {
        fprintf(stderr, "usage: %s <threads> <particles> [seed]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const int threads = parse_int_arg(argv[1], "threads", 1);
    const int n = parse_int_arg(argv[2], "particles", 2);
    const uint64_t seed = (argc == 4) ? (uint64_t)parse_int_arg(argv[3], "seed", 0) : 42u;

    Particle *p = (Particle *)malloc((size_t)n * sizeof *p);
    Vec2 *ref = (Vec2 *)malloc((size_t)n * sizeof *ref);
    Vec2 *bh = (Vec2 *)malloc((size_t)n * sizeof *bh);
    Vec2 *bh1 = (Vec2 *)malloc((size_t)n * sizeof *bh1);
    int *order = (int *)malloc((size_t)n * sizeof *order);
    if (!p || !ref || !bh || !bh1 || !order) {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }
    init_disk(p, n, seed);

    Tree tree;
    tree_init(&tree);

    printf("N=%d  threads=%d  SOFTENING=%g  MAX_DEPTH=%d  seed=%llu\n\n",
           n, threads, (double)SOFTENING, MAX_DEPTH, (unsigned long long)seed);

    /* ---------------- 1. accuracy sweep ---------------- */
    double t0 = wall_time();
    accel_direct(p, n, SOFTENING, ref, threads);
    const double t_direct = wall_time() - t0;

    t0 = wall_time();
    tree_build(&tree, p, n);
    tree_body_order(&tree, n, order);
    const double t_build = wall_time() - t0;

    printf("1. Barnes-Hut vs direct O(N^2) sum\n");
    printf("   direct: %.4f s    tree build: %.4f s (%d nodes, depth %d)\n\n",
           t_direct, t_build, tree.count, tree.depth);
    printf("   %6s  %14s  %12s  %12s  %10s  %9s\n", "theta", "global RMS err",
           "median rel", "99th pct rel", "force (s)", "vs direct");

    const double thetas[] = {0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0};
    const int nt = (int)(sizeof thetas / sizeof thetas[0]);
    double errs[16];
    for (int k = 0; k < nt; k++) {
        t0 = wall_time();
        accel_bh(&tree, p, n, order, thetas[k], SOFTENING, bh, threads);
        double t_bh = wall_time() - t0;
        double p50, p99;
        errs[k] = rms_error(bh, ref, n, &p50, &p99);
        printf("   %6.2f  %14.3e  %12.3e  %12.3e  %10.4f  %8.1fx\n",
               thetas[k], errs[k], p50, p99, t_bh, t_direct / t_bh);
    }
    printf("\n");
    check(errs[0] < 1e-13, "theta = 0 matches the direct sum to rounding error (< 1e-13)");
    int monotone = 1;
    for (int k = 1; k < nt; k++)
        if (!(errs[k] > errs[k - 1])) monotone = 0;
    check(monotone, "error grows with theta");

    /* ---------------- 2. determinism ---------------- */
    printf("\n2. Thread-count determinism (theta=%g)\n", (double)THETA);
    accel_bh(&tree, p, n, order, THETA, SOFTENING, bh1, 1);
    accel_bh(&tree, p, n, order, THETA, SOFTENING, bh, threads);
    check(memcmp(bh1, bh, (size_t)n * sizeof *bh) == 0,
          "1 thread and N threads give bitwise-identical accelerations");

    /* ---------------- 3. edge cases ---------------- */
    printf("\n3. Edge cases (theta = 0 vs direct)\n");
    const int ne = n < 2000 ? n : 2000;
    Tree et;
    tree_init(&et);

    init_disk(p, ne, seed);
    for (int i = 1; i <= 5 && i < ne; i++) { p[i].x = p[0].x; p[i].y = p[0].y; }
    double e = theta0_error(p, ne, threads, &et, bh, ref);
    printf("   6 coincident particles: depth %d, %d chained, RMS err %.3e\n", et.depth, et.chained, e);
    check(et.chained > 0 && e < 1e-13, "coincident particles: build terminates, forces exact");

    init_disk(p, ne, seed);
    p[0].x = 1e7;
    p[0].y = -3e6;
    e = theta0_error(p, ne, threads, &et, bh, ref);
    printf("   particle at (1e7, -3e6): root half-width %.3g, RMS err %.3e\n", et.nodes[0].half, e);
    check(e < 1e-13, "particle far outside the initial box is kept and forces are exact");
    tree_free(&et);

    /* ---------------- 4. energy ---------------- */
    printf("\n4. Energy drift, leapfrog DT=%g (informational)\n", (double)DT);
    energy_drift(1000, 250.0, 0.0, threads, seed);
    energy_drift(1000, 250.0, THETA, threads, seed);

    printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "ALL CHECKS PASSED",
           failures, failures == 1 ? "" : "s");

    tree_free(&tree);
    free(order);
    free(bh1);
    free(bh);
    free(ref);
    free(p);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
