/*
 * nbody.h - Barnes-Hut N-body simulation, CUDA version
 *
 * Same structure as the original cuda_version: the CPU builds a pointer-based
 * quadtree with insert()/subdivide() every step, and the GPU computes forces
 * (calculate_force_kernel) and moves particles (update_positions_kernel).
 *
 * What changed from the original:
 *  - flatten_tree() copies the CPU tree into a FlatNode array with int child
 *    indices, and that whole array goes to the GPU. The original copied only the
 *    root node, whose nw/ne/sw/se were host addresses the GPU could not follow.
 *  - calculate_force() walks the tree with an explicit stack instead of device
 *    recursion, and is __host__ __device__ so the CPU can check the GPU's answers.
 *  - forces are summed (+=) instead of overwritten (=)
 *  - cells are approximated by their center of mass, not their geometric center
 *  - a cell's size is its real width (the original root had size 1, so almost
 *    every particle was approximated by the root alone)
 *  - self-interaction is skipped by particle index (the original compared a host
 *    pointer with a device pointer, which never matched)
 *  - the root is sized to the bounding box every step, so particles that leave
 *    the initial box are no longer dropped
 *  - MAX_DEPTH cap: particles that still share a cell at that depth are chained
 *    in one leaf (coincident particles used to recurse forever)
 *  - softening, and a constant time step (the original used the loop counter)
 *
 * Parameters can be overridden at compile time, e.g. -DTHETA=0.7 -DDT=0.1
 */
#ifndef NBODY_CUDA_H
#define NBODY_CUDA_H

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD   /* lets the host-side code be compiled and tested without nvcc */
#endif

#ifndef DT
#define DT 0.25           /* time step */
#endif
#ifndef THETA
#define THETA 0.5         /* opening angle (was THRESHOLD = 0.7); 0 = exact */
#endif
#ifndef SOFTENING
#define SOFTENING 5.0     /* keeps forces finite when two particles get close */
#endif
#ifndef MAX_DEPTH
#define MAX_DEPTH 48
#endif

const double G = 1.0;             /* simulation units */
const double M_TOTAL = 1.0e4;     /* total mass, split across all particles */
const double x_limit = 1000.0;    /* initial disk is centered in [0, x_limit] x [0, y_limit] */
const double y_limit = 1000.0;
const double pi = 3.14159265358979323846;

/* Traversal stack bound: at most 3 unvisited siblings per level above the
 * current node, plus the 4 children of the current node. */
#define STACK_SIZE (3 * MAX_DEPTH + 8)

typedef struct Particle {
    double mass;
    double position_x, position_y;
    double force_x, force_y;
    double velocity_x, velocity_y;
} Particle;

/* CPU tree: built with pointers every step, like the original. */
typedef struct Node {
    double center_x, center_y;   /* geometric center of the cell */
    double half;                 /* half of the cell's width */
    double mass;                 /* total mass inside */
    double mx, my;               /* mass-weighted position sums; center of mass = mx/mass */
    int body;                    /* leaf: index of its particle (-1 = empty) */
    bool div;                    /* subdivided? */
    struct Node *child[4];       /* quadrant q = (x >= center_x) | (y >= center_y) << 1:
                                    0 = sw, 1 = se, 2 = nw, 3 = ne */
} Node;

/* GPU tree: the same tree, flattened into an array. */
typedef struct FlatNode {
    double com_x, com_y, mass;   /* center of mass and total mass */
    double center_x, center_y, half;
    int child[4];                /* index into the FlatNode array, -1 = empty */
    int start, count;            /* leaf: its particles are order[start .. start+count);
                                    internal node: count = 0 */
} FlatNode;

typedef struct Tree {
    Node *root;
    int *next;            /* next[i]: next particle chained in the same leaf at MAX_DEPTH */
    int nodes_created, depth, chained;
    FlatNode *flat;       /* flattened tree, root at index 0 */
    int flat_count, flat_cap;
    int *order;           /* particle indices in depth-first leaf order */
} Tree;

//////////////////////////////////////////////////////////////
//
//          PARTICLES
//
//////////////////////////////////////////////////////////////

/* splitmix64: same random sequence on every platform (rand() differs between
 * compilers: RAND_MAX is 32767 with MSVC), so runs are reproducible. */
static double rng_uniform(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (double)(z >> 11) * (1.0 / 9007199254740992.0); /* [0, 1) */
}

/* Rotating disk of particles centered in the box (same setup as c_version). */
static Particle *generate_random_particles(int num_particles, uint64_t seed)
{
    Particle *particles = (Particle *)malloc((size_t)num_particles * sizeof(Particle));
    if (particles == NULL) {
        fprintf(stderr, "out of memory\n");
        exit(EXIT_FAILURE);
    }
    const double cx = x_limit / 2, cy = y_limit / 2, R = 0.4 * x_limit;
    const double mean_mass = M_TOTAL / num_particles;
    double total_mass = 0;
    uint64_t s = seed;

    for (int i = 0; i < num_particles; i++) {
        double radius = R * sqrt(rng_uniform(&s));      /* uniform over the disk's area */
        double angle = 2 * pi * rng_uniform(&s);
        particles[i].position_x = cx + radius * cos(angle);
        particles[i].position_y = cy + radius * sin(angle);
        particles[i].mass = mean_mass * (0.5 + rng_uniform(&s));
        particles[i].force_x = 0;
        particles[i].force_y = 0;
        total_mass += particles[i].mass;
    }
    /* circular orbits: mass inside radius r ~ M (r/R)^2, so speed = omega * r */
    const double omega = sqrt(G * total_mass / (R * R * R));
    for (int i = 0; i < num_particles; i++) {
        particles[i].velocity_x = -omega * (particles[i].position_y - cy);
        particles[i].velocity_y = omega * (particles[i].position_x - cx);
    }
    return particles;
}

//////////////////////////////////////////////////
//
//     QUAD   TREE    IMPLEMENTATION  (CPU)
//
//////////////////////////////////////////////////

static Node *create_node(Tree *tree, double x, double y, double half)
{
    Node *node = (Node *)malloc(sizeof(Node));
    if (node == NULL) {
        fprintf(stderr, "out of memory\n");
        exit(EXIT_FAILURE);
    }
    node->center_x = x;
    node->center_y = y;
    node->half = half;
    node->mass = node->mx = node->my = 0;
    node->body = -1;
    node->div = false;
    node->child[0] = node->child[1] = node->child[2] = node->child[3] = NULL;
    tree->nodes_created++;
    return node;
}

static void subdivide(Tree *tree, Node *node)
{
    double h = node->half / 2;
    node->div = true;
    node->child[0] = create_node(tree, node->center_x - h, node->center_y - h, h);  /* sw */
    node->child[1] = create_node(tree, node->center_x + h, node->center_y - h, h);  /* se */
    node->child[2] = create_node(tree, node->center_x - h, node->center_y + h, h);  /* nw */
    node->child[3] = create_node(tree, node->center_x + h, node->center_y + h, h);  /* ne */
}

/* Every point maps to exactly one child (the original's contains() tests could
 * match none, and the particle was silently dropped). */
static inline int quadrant(const Node *node, double x, double y)
{
    return (x >= node->center_x) | ((y >= node->center_y) << 1);
}

static void insert(Tree *tree, Node *node, const Particle *p, int i, int depth)
{
    const double m = p[i].mass, x = p[i].position_x, y = p[i].position_y;

    if (!node->div) {
        if (node->body < 0) {                    /* empty leaf: take it */
            node->body = i;
            tree->next[i] = -1;
            node->mass = m;
            node->mx = m * x;
            node->my = m * y;
            if (depth > tree->depth) tree->depth = depth;
            return;
        }
        if (depth >= MAX_DEPTH) {                /* still sharing a cell this deep: chain */
            tree->next[i] = node->body;
            node->body = i;
            node->mass += m;
            node->mx += m * x;
            node->my += m * y;
            tree->chained++;
            return;
        }
        /* occupied leaf: subdivide and move the resident particle down */
        int old = node->body;
        node->body = -1;
        subdivide(tree, node);
        insert(tree, node->child[quadrant(node, p[old].position_x, p[old].position_y)], p, old, depth + 1);
    }
    node->mass += m;
    node->mx += m * x;
    node->my += m * y;
    insert(tree, node->child[quadrant(node, x, y)], p, i, depth + 1);
}

static void free_tree(Node *node)
{
    if (node == NULL) return;
    for (int q = 0; q < 4; q++) free_tree(node->child[q]);
    free(node);
}

static void tree_init(Tree *tree, int num_particles)
{
    tree->root = NULL;
    tree->next = (int *)malloc((size_t)num_particles * sizeof(int));
    tree->order = (int *)malloc((size_t)num_particles * sizeof(int));
    tree->flat = NULL;
    tree->flat_count = tree->flat_cap = 0;
    tree->nodes_created = tree->depth = tree->chained = 0;
    if (tree->next == NULL || tree->order == NULL) {
        fprintf(stderr, "out of memory\n");
        exit(EXIT_FAILURE);
    }
}

static void tree_destroy(Tree *tree)
{
    free_tree(tree->root);
    free(tree->next);
    free(tree->order);
    free(tree->flat);
}

/* Rebuild the tree from the current positions. */
static void build_tree(Tree *tree, const Particle *p, int num_particles)
{
    free_tree(tree->root);
    tree->nodes_created = tree->depth = tree->chained = 0;

    double xmin = p[0].position_x, xmax = xmin, ymin = p[0].position_y, ymax = ymin;
    for (int i = 1; i < num_particles; i++) {
        xmin = fmin(xmin, p[i].position_x);
        xmax = fmax(xmax, p[i].position_x);
        ymin = fmin(ymin, p[i].position_y);
        ymax = fmax(ymax, p[i].position_y);
    }
    double half = 0.5 * fmax(xmax - xmin, ymax - ymin);
    half = (half > 0) ? half * (1 + 1e-12) : 1.0;

    tree->root = create_node(tree, (xmin + xmax) / 2, (ymin + ymax) / 2, half);
    for (int i = 0; i < num_particles; i++) insert(tree, tree->root, p, i, 0);
}

/* Depth-first copy of one node and its non-empty children. Leaves append their
 * particles to tree->order, so order[] lists particles in tree order. */
static int flatten_node(Tree *tree, const Node *node, int *k)
{
    int idx = tree->flat_count++;
    FlatNode f;
    f.mass = node->mass;
    f.com_x = node->mx / node->mass;
    f.com_y = node->my / node->mass;
    f.center_x = node->center_x;
    f.center_y = node->center_y;
    f.half = node->half;
    f.child[0] = f.child[1] = f.child[2] = f.child[3] = -1;
    f.start = *k;
    f.count = 0;
    if (!node->div)
        for (int j = node->body; j >= 0; j = tree->next[j]) {
            tree->order[(*k)++] = j;
            f.count++;
        }
    tree->flat[idx] = f;

    if (node->div)
        for (int q = 0; q < 4; q++)
            if (node->child[q]->mass > 0)   /* skip empty quadrants */
                tree->flat[idx].child[q] = flatten_node(tree, node->child[q], k);
    return idx;
}

static void flatten_tree(Tree *tree, int num_particles)
{
    if (tree->nodes_created > tree->flat_cap) {
        free(tree->flat);
        tree->flat_cap = tree->nodes_created + tree->nodes_created / 2;
        tree->flat = (FlatNode *)malloc((size_t)tree->flat_cap * sizeof(FlatNode));
        if (tree->flat == NULL) {
            fprintf(stderr, "out of memory\n");
            exit(EXIT_FAILURE);
        }
    }
    tree->flat_count = 0;
    int k = 0;
    flatten_node(tree, tree->root, &k);
    if (k != num_particles) {
        fprintf(stderr, "flatten_tree: placed %d of %d particles\n", k, num_particles);
        exit(EXIT_FAILURE);
    }
}

//////////////////////////////////////////////////////////////
//
//         BARNES    HUT    ALGORITHM   (runs on CPU and GPU)
//
//////////////////////////////////////////////////////////////

/*
 * Force on particle i. A cell is approximated by its center of mass when
 * size/d < theta and particle i is not inside it; otherwise its children are
 * visited. Leaves are summed exactly, skipping i itself.
 */
HD inline void calculate_force(const Particle *p, const FlatNode *nodes, const int *order,
                               int i, double theta2, double eps2, double *fx, double *fy)
{
    int stack[STACK_SIZE];
    int sp = 0;
    const double xi = p[i].position_x, yi = p[i].position_y;
    double ax = 0, ay = 0;

    stack[sp++] = 0; /* root */
    while (sp > 0) {
        const FlatNode *node = &nodes[stack[--sp]];

        if (node->count > 0) {                               /* leaf: exact */
            for (int c = node->start; c < node->start + node->count; c++) {
                int j = order[c];
                if (j == i) continue;
                double dx = p[j].position_x - xi, dy = p[j].position_y - yi;
                double r2 = dx * dx + dy * dy + eps2;
                double s = G * p[j].mass / (r2 * sqrt(r2));
                ax += s * dx;
                ay += s * dy;
            }
            continue;
        }

        double dx = node->com_x - xi, dy = node->com_y - yi;
        double d2 = dx * dx + dy * dy;
        double size = 2 * node->half;
        bool inside = fabs(xi - node->center_x) <= node->half && fabs(yi - node->center_y) <= node->half;

        if (!inside && size * size < theta2 * d2) {          /* far away: use the whole cell */
            double r2 = d2 + eps2;
            double s = G * node->mass / (r2 * sqrt(r2));
            ax += s * dx;
            ay += s * dy;
        } else {                                             /* too close: open it */
            for (int q = 3; q >= 0; q--)
                if (node->child[q] >= 0) stack[sp++] = node->child[q];
        }
    }
    *fx = p[i].mass * ax;
    *fy = p[i].mass * ay;
}

#ifdef __CUDACC__
/* One thread per particle. With use_order, thread k takes the k-th particle in
 * tree order, so the threads of a warp handle nearby particles and follow
 * similar paths through the tree. */
__global__ void calculate_force_kernel(Particle *particles, const FlatNode *nodes, const int *order,
                                       int num_particles, double theta2, double eps2, int use_order)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_particles) {
        int i = use_order ? order[tid] : tid;
        double fx, fy;
        calculate_force(particles, nodes, order, i, theta2, eps2, &fx, &fy);
        particles[i].force_x = fx;
        particles[i].force_y = fy;
    }
}

__global__ void update_positions_kernel(Particle *particles, double time_step, int num_particles)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_particles) {
        Particle *particle = &particles[tid];
        double acceleration_x = particle->force_x / particle->mass;
        double acceleration_y = particle->force_y / particle->mass;
        particle->velocity_x += acceleration_x * time_step;
        particle->velocity_y += acceleration_y * time_step;
        particle->position_x += particle->velocity_x * time_step;
        particle->position_y += particle->velocity_y * time_step;
    }
}
#endif

//////////////////////////////////////////////////////////////
//
//          CPU REFERENCES  (used by --validate)
//
//////////////////////////////////////////////////////////////

/* Same Barnes-Hut function, run on the CPU over the same flattened tree. */
static void forces_cpu(const Particle *p, int n, const Tree *tree, double theta, double *fx, double *fy)
{
    for (int i = 0; i < n; i++)
        calculate_force(p, tree->flat, tree->order, i, theta * theta, SOFTENING * SOFTENING, &fx[i], &fy[i]);
}

/* Exact O(N^2) sum with the same softening. */
static void forces_direct(const Particle *p, int n, double *fx, double *fy)
{
    const double eps2 = SOFTENING * SOFTENING;
    for (int i = 0; i < n; i++) {
        double ax = 0, ay = 0;
        for (int j = 0; j < n; j++) {
            if (j == i) continue;
            double dx = p[j].position_x - p[i].position_x, dy = p[j].position_y - p[i].position_y;
            double r2 = dx * dx + dy * dy + eps2;
            double s = G * p[j].mass / (r2 * sqrt(r2));
            ax += s * dx;
            ay += s * dy;
        }
        fx[i] = p[i].mass * ax;
        fy[i] = p[i].mass * ay;
    }
}

#endif /* NBODY_CUDA_H */
