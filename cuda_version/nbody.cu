#include "nbody.h"

#include <chrono>
#include <cstring>

// nvcc -O3 -arch=native -o nbody nbody.cu
//
// usage: ./nbody [particles=10000] [steps=1000] [seed] [--validate] [--no-order] [--block=N]
//
// Each step, like the original: the CPU builds the tree from the current
// positions, the GPU computes forces and updates positions, and the positions
// come back to the CPU for the next tree build.

/* Every CUDA call is checked. The original ignored errors, so a failed kernel
 * (e.g. an illegal address) went unnoticed and the timings still printed. */
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n  in %s\n", __FILE__,     \
                    __LINE__, cudaGetErrorString(err_), #call);                 \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

static double now_seconds()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/* Device buffers, allocated once (the original did cudaMalloc/cudaFree every step). */
struct Gpu {
    Particle *particles = nullptr;
    FlatNode *nodes = nullptr;
    int *order = nullptr;
    int node_cap = 0, num_particles = 0, block_size = 256, num_blocks = 0;
    bool use_order = true;
    cudaEvent_t ev[5];
    double ms_h2d = 0, ms_force = 0, ms_update = 0, ms_d2h = 0;
};

static void gpu_init(Gpu *g, int num_particles, int block_size, bool use_order)
{
    g->num_particles = num_particles;
    g->block_size = block_size;
    g->num_blocks = (num_particles + block_size - 1) / block_size;
    g->use_order = use_order;
    CUDA_CHECK(cudaMalloc(&g->particles, (size_t)num_particles * sizeof(Particle)));
    CUDA_CHECK(cudaMalloc(&g->order, (size_t)num_particles * sizeof(int)));
    for (int e = 0; e < 5; e++) CUDA_CHECK(cudaEventCreate(&g->ev[e]));
}

static void gpu_free(Gpu *g)
{
    CUDA_CHECK(cudaFree(g->particles));
    CUDA_CHECK(cudaFree(g->nodes));
    CUDA_CHECK(cudaFree(g->order));
    for (int e = 0; e < 5; e++) CUDA_CHECK(cudaEventDestroy(g->ev[e]));
}

/* The node count changes every step; reallocate only when it outgrows the buffer. */
static void gpu_upload_tree(Gpu *g, const Tree *tree)
{
    if (tree->flat_count > g->node_cap) {
        CUDA_CHECK(cudaFree(g->nodes));
        g->node_cap = tree->flat_count + tree->flat_count / 2;
        CUDA_CHECK(cudaMalloc(&g->nodes, (size_t)g->node_cap * sizeof(FlatNode)));
    }
    CUDA_CHECK(cudaMemcpy(g->nodes, tree->flat, (size_t)tree->flat_count * sizeof(FlatNode),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g->order, tree->order, (size_t)g->num_particles * sizeof(int),
                          cudaMemcpyHostToDevice));
}

static void launch_forces(Gpu *g, double theta)
{
    calculate_force_kernel<<<g->num_blocks, g->block_size>>>(
        g->particles, g->nodes, g->order, g->num_particles, theta * theta,
        SOFTENING * SOFTENING, g->use_order ? 1 : 0);
    CUDA_CHECK(cudaGetLastError());   /* launch errors; errors inside the kernel surface at the next sync */
}

struct Timers {
    double build = 0, flatten = 0;
};

/* One simulation step. On entry the host copy of the particles is current;
 * on exit both copies hold the new positions. */
static void step(Gpu *g, Tree *tree, Particle *particles, Timers *t)
{
    const int n = g->num_particles;
    double t0 = now_seconds();
    build_tree(tree, particles, n);
    double t1 = now_seconds();
    flatten_tree(tree, n);
    double t2 = now_seconds();
    t->build += t1 - t0;
    t->flatten += t2 - t1;

    CUDA_CHECK(cudaEventRecord(g->ev[0]));
    gpu_upload_tree(g, tree);
    CUDA_CHECK(cudaEventRecord(g->ev[1]));
    launch_forces(g, THETA);
    CUDA_CHECK(cudaEventRecord(g->ev[2]));
    update_positions_kernel<<<g->num_blocks, g->block_size>>>(g->particles, DT, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(g->ev[3]));
    CUDA_CHECK(cudaMemcpy(particles, g->particles, (size_t)n * sizeof(Particle), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(g->ev[4]));
    CUDA_CHECK(cudaEventSynchronize(g->ev[4]));

    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, g->ev[0], g->ev[1])); g->ms_h2d += ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, g->ev[1], g->ev[2])); g->ms_force += ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, g->ev[2], g->ev[3])); g->ms_update += ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, g->ev[3], g->ev[4])); g->ms_d2h += ms;
}

//////////////////////////////////////////////////////////////
//
//          VALIDATION
//
//////////////////////////////////////////////////////////////

/* RMS of the difference, relative to the RMS of the reference. */
static double rms_diff(const double *ax, const double *ay, const double *bx, const double *by, int n,
                       int *identical)
{
    double num = 0, den = 0;
    int same = 0;
    for (int i = 0; i < n; i++) {
        double dx = ax[i] - bx[i], dy = ay[i] - by[i];
        num += dx * dx + dy * dy;
        den += bx[i] * bx[i] + by[i] * by[i];
        if (ax[i] == bx[i] && ay[i] == by[i]) same++;
    }
    if (identical) *identical = same;
    return sqrt(num / den);
}

/* Build the tree, run the force kernel once, and copy the GPU's forces out. */
static void gpu_forces_once(Gpu *g, Tree *tree, const Particle *p, double theta, double *fx, double *fy,
                            Particle *scratch)
{
    const int n = g->num_particles;
    build_tree(tree, p, n);
    flatten_tree(tree, n);
    CUDA_CHECK(cudaMemcpy(g->particles, p, (size_t)n * sizeof(Particle), cudaMemcpyHostToDevice));
    gpu_upload_tree(g, tree);
    launch_forces(g, theta);
    CUDA_CHECK(cudaMemcpy(scratch, g->particles, (size_t)n * sizeof(Particle), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; i++) {
        fx[i] = scratch[i].force_x;
        fy[i] = scratch[i].force_y;
    }
}

static int validate(int n, uint64_t seed, int block_size, bool use_order)
{
    int failures = 0;
    Particle *p = generate_random_particles(n, seed);
    Particle *scratch = (Particle *)malloc((size_t)n * sizeof(Particle));
    double *gx = (double *)malloc((size_t)n * sizeof(double)), *gy = (double *)malloc((size_t)n * sizeof(double));
    double *cx = (double *)malloc((size_t)n * sizeof(double)), *cy = (double *)malloc((size_t)n * sizeof(double));
    if (!scratch || !gx || !gy || !cx || !cy) {
        fprintf(stderr, "out of memory\n");
        exit(EXIT_FAILURE);
    }
    Tree tree;
    tree_init(&tree, n);
    Gpu g;
    gpu_init(&g, n, block_size, use_order);

    printf("Validation, N=%d\n", n);

    /* 1. same tree and theta: the GPU must reproduce the CPU */
    gpu_forces_once(&g, &tree, p, THETA, gx, gy, scratch);
    forces_cpu(p, n, &tree, THETA, cx, cy);
    int same;
    double d = rms_diff(gx, gy, cx, cy, n, &same);
    bool ok = d < 1e-12;
    printf("  [%s] GPU vs CPU, same tree, theta=%g: RMS diff %.2e, %d/%d bitwise identical\n",
           ok ? "PASS" : "FAIL", (double)THETA, d, same, n);
    failures += !ok;

    /* 2. theta = 0 never approximates, so it must match the exact O(N^2) sum,
     *    including the two cases that broke the original */
    const char *names[3] = {"rotating disk", "6 particles at the same point", "1 particle at (1e7, -3e6)"};
    for (int c = 0; c < 3; c++) {
        free(p);
        p = generate_random_particles(n, seed);
        if (c == 1)
            for (int i = 1; i <= 5; i++) {
                p[i].position_x = p[0].position_x;
                p[i].position_y = p[0].position_y;
            }
        if (c == 2) {
            p[0].position_x = 1e7;
            p[0].position_y = -3e6;
        }
        gpu_forces_once(&g, &tree, p, 0.0, gx, gy, scratch);
        forces_direct(p, n, cx, cy);
        d = rms_diff(gx, gy, cx, cy, n, nullptr);
        ok = d < 1e-13;
        printf("  [%s] GPU theta=0 vs exact O(N^2) sum, %s: RMS error %.2e (tree depth %d)\n",
               ok ? "PASS" : "FAIL", names[c], d, tree.depth);
        failures += !ok;
    }

    gpu_free(&g);
    tree_destroy(&tree);
    free(cy); free(cx); free(gy); free(gx);
    free(scratch);
    free(p);
    printf("%s\n\n", failures ? "VALIDATION FAILED" : "VALIDATION PASSED");
    return failures;
}

//////////////////////////////////////////////////////////////
//
//          MAIN
//
//////////////////////////////////////////////////////////////

static int parse_int(const char *s, const char *what, int min_value)
{
    char *end = nullptr;
    long v = strtol(s, &end, 10);   /* base 10 (the original's Get_args used base 16) */
    if (end == s || *end != '\0' || v < min_value || v > 1000000000L) {
        fprintf(stderr, "invalid %s: '%s'\n", what, s);
        exit(EXIT_FAILURE);
    }
    return (int)v;
}

int main(int argc, char *argv[])
{
    int num_particles = 10000, num_steps = 1000, block_size = 256, positional = 0;
    uint64_t seed = 42;
    bool do_validate = false, use_order = true;

    for (int a = 1; a < argc; a++) {
        if (strcmp(argv[a], "--validate") == 0) do_validate = true;
        else if (strcmp(argv[a], "--no-order") == 0) use_order = false;
        else if (strncmp(argv[a], "--block=", 8) == 0) block_size = parse_int(argv[a] + 8, "block size", 32);
        else if (argv[a][0] != '-' && positional == 0) { num_particles = parse_int(argv[a], "particles", 2); positional++; }
        else if (argv[a][0] != '-' && positional == 1) { num_steps = parse_int(argv[a], "steps", 1); positional++; }
        else if (argv[a][0] != '-' && positional == 2) { seed = (uint64_t)parse_int(argv[a], "seed", 0); positional++; }
        else {
            fprintf(stderr, "usage: %s [particles] [steps] [seed] [--validate] [--no-order] [--block=N]\n", argv[0]);
            return EXIT_FAILURE;
        }
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (compute capability %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor,
           prop.multiProcessorCount);
    printf("N=%d  steps=%d  DT=%g  THETA=%g  SOFTENING=%g  block size=%d  thread order=%s  seed=%llu\n\n",
           num_particles, num_steps, (double)DT, (double)THETA, (double)SOFTENING, block_size,
           use_order ? "tree" : "index", (unsigned long long)seed);

    if (do_validate) {
        int nv = num_particles < 10000 ? num_particles : 10000;   /* the O(N^2) reference is slow */
        if (validate(nv, seed, block_size, use_order) != 0) return EXIT_FAILURE;
    }

    // Generate n particles
    Particle *particles = generate_random_particles(num_particles, seed);
    Tree tree;
    tree_init(&tree, num_particles);
    Gpu g;
    gpu_init(&g, num_particles, block_size, use_order);
    CUDA_CHECK(cudaMemcpy(g.particles, particles, (size_t)num_particles * sizeof(Particle),
                          cudaMemcpyHostToDevice));

    /* warm-up launch (first launch pays one-time setup costs), not timed */
    build_tree(&tree, particles, num_particles);
    flatten_tree(&tree, num_particles);
    gpu_upload_tree(&g, &tree);
    launch_forces(&g, THETA);
    CUDA_CHECK(cudaDeviceSynchronize());

    Timers t;
    const double start = now_seconds();
    for (int s = 0; s < num_steps; s++) step(&g, &tree, particles, &t);
    const double total = now_seconds() - start;

    double checksum = 0;
    for (int i = 0; i < num_particles; i++) checksum += particles[i].position_x + particles[i].position_y;

    const double h2d = g.ms_h2d / 1e3, force = g.ms_force / 1e3, update = g.ms_update / 1e3, d2h = g.ms_d2h / 1e3;
    printf("tree: %d nodes on GPU (%d built), depth %d, %d chained at MAX_DEPTH\n", tree.flat_count,
           tree.nodes_created, tree.depth, tree.chained);
    printf("  %-16s %9.4f s  (%5.1f%%)  %8.3f ms/step  [CPU]\n", "build tree", t.build,
           100 * t.build / total, 1e3 * t.build / num_steps);
    printf("  %-16s %9.4f s  (%5.1f%%)  %8.3f ms/step  [CPU]\n", "flatten tree", t.flatten,
           100 * t.flatten / total, 1e3 * t.flatten / num_steps);
    printf("  %-16s %9.4f s  (%5.1f%%)  %8.3f ms/step  [PCIe]\n", "copy tree H2D", h2d,
           100 * h2d / total, 1e3 * h2d / num_steps);
    printf("  %-16s %9.4f s  (%5.1f%%)  %8.3f ms/step  [GPU]\n", "force kernel", force,
           100 * force / total, 1e3 * force / num_steps);
    printf("  %-16s %9.4f s  (%5.1f%%)  %8.3f ms/step  [GPU]\n", "update kernel", update,
           100 * update / total, 1e3 * update / num_steps);
    printf("  %-16s %9.4f s  (%5.1f%%)  %8.3f ms/step  [PCIe]\n", "copy particles", d2h,
           100 * d2h / total, 1e3 * d2h / num_steps);
    printf("  %-16s %9.4f s             %8.3f ms/step\n", "total", total, 1e3 * total / num_steps);
    printf("checksum %.17g\n", checksum);

    gpu_free(&g);
    tree_destroy(&tree);
    free(particles);
    return 0;
}
