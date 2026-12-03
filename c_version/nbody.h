/*
 * nbody.h - 2D Barnes-Hut N-body simulation (C11 + OpenMP)
 *
 * The quadtree lives in one flat array of Nodes with integer child indices,
 * reused across steps (no malloc per node). The force traversal uses an
 * explicit stack, the same scheme as the CUDA version's kernel.
 *
 * Compile-time parameters (override with -DNAME=value):
 *   DT          fixed integration time step
 *   THETA       Barnes-Hut opening angle (0 = exact direct sum through the tree)
 *   SOFTENING   Plummer softening length (keeps close encounters finite)
 *   MAX_DEPTH   tree depth cap; bodies that still share a cell at this depth
 *               are chained in one leaf (handles coincident particles)
 */
#ifndef NBODY_H
#define NBODY_H

#include <math.h>
#include <stdint.h>

/* Defaults chosen from an energy-conservation sweep (N=1000, t=250, exact forces):
 *   DT=0.5,  SOFTENING=2: |dE/E| 1.7e-1   (step too coarse for close encounters)
 *   DT=0.25, SOFTENING=5: |dE/E| 2.1e-4
 *   DT=0.1,  SOFTENING=5: |dE/E| 2.8e-5   (~DT^2: second-order leapfrog)      */
#ifndef DT
#define DT 0.25
#endif
#ifndef THETA
#define THETA 0.5
#endif
#ifndef SOFTENING
#define SOFTENING 5.0
#endif
#ifndef MAX_DEPTH
#define MAX_DEPTH 48
#endif

#define G_CONST  1.0      /* simulation units */
#define M_TOTAL  1.0e4    /* total mass, split across all particles */
#define BOX      1000.0   /* initial conditions and the visual live in [0, BOX]^2 */

/* Traversal stack bound: each level above the current node leaves at most
 * 3 unvisited siblings on the stack, plus 4 children of the current node. */
#define BH_STACK_SIZE (3 * MAX_DEPTH + 8)

/* Node.body values that are not particle indices */
#define NODE_EMPTY    (-1)
#define NODE_INTERNAL (-2)

typedef struct {
    double x, y;      /* read by every thread during the force phase */
    double mass;
    double vx, vy;
} Particle;

typedef struct {
    double x, y;
} Vec2;

typedef struct {
    double cx, cy, half;   /* geometric cell: center and half-width */
    double mass;           /* total mass in the cell */
    double com_x, com_y;   /* center of mass */
    int child[4];          /* node index or -1; quadrant q = (x>=cx) | (y>=cy)<<1 */
    int body;              /* leaf: head of particle list in Tree.next; else NODE_EMPTY/NODE_INTERNAL */
} Node;

typedef struct {
    Node *nodes;
    int count, capacity;
    int *next;             /* next[i]: next particle in the same leaf, -1 = end */
    int next_cap;
    int depth;             /* deepest level reached in the last build */
    int chained;           /* particles chained at MAX_DEPTH in the last build */
} Tree;

/* ---------------- setup / utilities ---------------- */
void   init_disk(Particle *p, int n, uint64_t seed);
int    parse_int_arg(const char *s, const char *what, int min_value);
double wall_time(void);

/* ---------------- tree ---------------- */
void tree_init(Tree *t);
void tree_free(Tree *t);
void tree_build(Tree *t, const Particle *p, int n);       /* root sized to the bounding box */
void tree_body_order(const Tree *t, int n, int *order);    /* particles in depth-first leaf order */

/* ---------------- physics ---------------- */
void   accel_bh(const Tree *t, const Particle *p, int n, const int *order,
                double theta, double eps, Vec2 *acc, int threads);
void   accel_direct(const Particle *p, int n, double eps, Vec2 *acc, int threads);
void   kick(Particle *p, const Vec2 *acc, int n, double h, int threads);   /* v += a*h */
void   drift(Particle *p, int n, double h, int threads);                  /* x += v*h */
double total_energy(const Particle *p, int n, double eps, int threads);

/*
 * Barnes-Hut acceleration on particle i. Iterative depth-first traversal with
 * an explicit stack (bounded by BH_STACK_SIZE, no recursion).
 *
 * A cell is approximated by its center of mass when (size / d) < theta and the
 * particle is not inside the cell. The "not inside" rule means a particle never
 * feels itself through a cell's aggregate mass; at a leaf, self is skipped by index.
 * Accelerations are summed (+=) over every contributing cell.
 */
static inline void bh_accel(const Node *nodes, const int *next, const Particle *p,
                                  int i, double theta2, double eps2,
                                  double *ax_out, double *ay_out)
{
    int stack[BH_STACK_SIZE];
    int sp = 0;
    const double xi = p[i].x, yi = p[i].y;
    double ax = 0.0, ay = 0.0;

    stack[sp++] = 0; /* root */
    while (sp > 0) {
        const Node *nd = &nodes[stack[--sp]];

        if (nd->body >= 0) {                 /* leaf: exact sum over its particles */
            for (int j = nd->body; j >= 0; j = next[j]) {
                if (j == i) continue;
                double dx = p[j].x - xi, dy = p[j].y - yi;
                double r2 = dx * dx + dy * dy + eps2;
                double s = G_CONST * p[j].mass / (r2 * sqrt(r2));
                ax += s * dx;
                ay += s * dy;
            }
            continue;
        }
        if (nd->body == NODE_EMPTY) continue;

        double dx = nd->com_x - xi, dy = nd->com_y - yi;
        double d2 = dx * dx + dy * dy;
        double size = 2.0 * nd->half;
        int inside = fabs(xi - nd->cx) <= nd->half && fabs(yi - nd->cy) <= nd->half;

        if (!inside && size * size < theta2 * d2) {   /* far enough: use the aggregate */
            double r2 = d2 + eps2;
            double s = G_CONST * nd->mass / (r2 * sqrt(r2));
            ax += s * dx;
            ay += s * dy;
        } else {                                      /* too close: open the cell */
            for (int c = 3; c >= 0; c--)
                if (nd->child[c] >= 0) stack[sp++] = nd->child[c];
        }
    }
    *ax_out = ax;
    *ay_out = ay;
}

#endif /* NBODY_H */
