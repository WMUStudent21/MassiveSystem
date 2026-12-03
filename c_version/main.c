/*
 * main.c - benchmark: ./nbody <threads> <particles> <steps> [seed]
 *
 * Leapfrog (kick-drift-kick) with a fixed DT. Prints per-phase timing and a
 * checksum of the final state; the checksum must be identical for every thread
 * count, because each particle's force is computed by one thread in a fixed order.
 */
#include "nbody.h"

#include <stdio.h>
#include <stdlib.h>

static void usage(const char *prog)
{
    fprintf(stderr, "usage: %s <threads> <particles> <steps> [seed]\n", prog);
    exit(EXIT_FAILURE);
}

int main(int argc, char *argv[])
{
    if (argc < 4 || argc > 5) usage(argv[0]);
    const int threads = parse_int_arg(argv[1], "threads", 1);
    const int n = parse_int_arg(argv[2], "particles", 2);
    const int steps = parse_int_arg(argv[3], "steps", 1);
    const uint64_t seed = (argc == 5) ? (uint64_t)parse_int_arg(argv[4], "seed", 0) : 42u;

    Particle *p = (Particle *)malloc((size_t)n * sizeof *p);
    Vec2 *acc = (Vec2 *)malloc((size_t)n * sizeof *acc);
    int *order = (int *)malloc((size_t)n * sizeof *order);
    if (!p || !acc || !order) {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }
    init_disk(p, n, seed);

    Tree tree;
    tree_init(&tree);

    /* initial accelerations (not timed) */
    tree_build(&tree, p, n);
    tree_body_order(&tree, n, order);
    accel_bh(&tree, p, n, order, THETA, SOFTENING, acc, threads);

    double t_build = 0.0, t_force = 0.0, t_integrate = 0.0, t0;
    const double t_start = wall_time();

    for (int s = 0; s < steps; s++) {
        t0 = wall_time();
        kick(p, acc, n, 0.5 * DT, threads);
        drift(p, n, DT, threads);
        t_integrate += wall_time() - t0;

        t0 = wall_time();
        tree_build(&tree, p, n);
        tree_body_order(&tree, n, order);
        t_build += wall_time() - t0;

        t0 = wall_time();
        accel_bh(&tree, p, n, order, THETA, SOFTENING, acc, threads);
        t_force += wall_time() - t0;

        t0 = wall_time();
        kick(p, acc, n, 0.5 * DT, threads);
        t_integrate += wall_time() - t0;
    }
    const double t_total = wall_time() - t_start;

    double checksum = 0.0;
    for (int i = 0; i < n; i++) checksum += p[i].x + p[i].y;

    printf("threads=%d  N=%d  steps=%d  DT=%g  THETA=%g  SOFTENING=%g  seed=%llu\n",
           threads, n, steps, (double)DT, (double)THETA, (double)SOFTENING,
           (unsigned long long)seed);
    printf("tree: %d nodes, depth %d, %d chained at MAX_DEPTH\n",
           tree.count, tree.depth, tree.chained);
    printf("  %-10s %10.4f s  (%5.1f%%)  %8.3f ms/step   [serial]\n", "build", t_build,
           100.0 * t_build / t_total, 1e3 * t_build / steps);
    printf("  %-10s %10.4f s  (%5.1f%%)  %8.3f ms/step   [OpenMP]\n", "force", t_force,
           100.0 * t_force / t_total, 1e3 * t_force / steps);
    printf("  %-10s %10.4f s  (%5.1f%%)  %8.3f ms/step   [OpenMP]\n", "integrate", t_integrate,
           100.0 * t_integrate / t_total, 1e3 * t_integrate / steps);
    printf("  %-10s %10.4f s           %8.3f ms/step\n", "total", t_total, 1e3 * t_total / steps);
    printf("checksum %.17g\n", checksum);

    tree_free(&tree);
    free(order);
    free(acc);
    free(p);
    return 0;
}
