/*
 * nbody.c - tree construction, force computation and integration
 */
#include "nbody.h"

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

static const double PI = 3.14159265358979323846;

/* ------------------------------------------------------------------ */
/* utilities                                                          */
/* ------------------------------------------------------------------ */

double wall_time(void) { return omp_get_wtime(); }

/* Strict base-10 parse (the original used base 16, so "10" meant 16). */
int parse_int_arg(const char *s, const char *what, int min_value)
{
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < min_value || v > INT_MAX) {
        fprintf(stderr, "invalid %s: '%s' (expected an integer >= %d)\n", what, s, min_value);
        exit(EXIT_FAILURE);
    }
    return (int)v;
}

static void *xmalloc(size_t bytes)
{
    void *ptr = malloc(bytes);
    if (ptr == NULL) {
        fprintf(stderr, "out of memory (%zu bytes)\n", bytes);
        exit(EXIT_FAILURE);
    }
    return ptr;
}

/* splitmix64: same sequence on every platform (rand() is not: RAND_MAX is 32767 on MSVC) */
static double rng_uniform(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (double)(z >> 11) * (1.0 / 9007199254740992.0); /* [0, 1) */
}

/* Rotating uniform disk centered in the box. Total mass is fixed at M_TOTAL,
 * so the dynamics (and a sensible DT) do not depend on N. */
void init_disk(Particle *p, int n, uint64_t seed)
{
    const double cx = 0.5 * BOX, cy = 0.5 * BOX, R = 0.4 * BOX;
    const double m_mean = M_TOTAL / n;
    uint64_t s = seed;
    double m_total = 0.0;

    for (int i = 0; i < n; i++) {
        double r = R * sqrt(rng_uniform(&s));        /* uniform surface density */
        double a = 2.0 * PI * rng_uniform(&s);
        p[i].x = cx + r * cos(a);
        p[i].y = cy + r * sin(a);
        p[i].mass = m_mean * (0.5 + rng_uniform(&s)); /* unequal masses exercise center-of-mass code */
        m_total += p[i].mass;
    }
    /* enclosed mass ~ M (r/R)^2  =>  circular speed v = omega * r */
    const double omega = sqrt(G_CONST * m_total / (R * R * R));
    for (int i = 0; i < n; i++) {
        p[i].vx = -omega * (p[i].y - cy);
        p[i].vy = omega * (p[i].x - cx);
    }
}

/* ------------------------------------------------------------------ */
/* quadtree                                                           */
/* ------------------------------------------------------------------ */

void tree_init(Tree *t) { memset(t, 0, sizeof *t); }

void tree_free(Tree *t)
{
    free(t->nodes);
    free(t->next);
    memset(t, 0, sizeof *t);
}

/* Returns an index, never a pointer: the pool may be reallocated. */
static int new_node(Tree *t, double cx, double cy, double half)
{
    if (t->count == t->capacity) {
        int cap = t->capacity ? 2 * t->capacity : 1024;
        Node *grown = (Node *)realloc(t->nodes, (size_t)cap * sizeof(Node));
        if (grown == NULL) {
            fprintf(stderr, "out of memory growing tree to %d nodes\n", cap);
            exit(EXIT_FAILURE);
        }
        t->nodes = grown;
        t->capacity = cap;
    }
    Node *nd = &t->nodes[t->count];
    nd->cx = cx;
    nd->cy = cy;
    nd->half = half;
    nd->mass = 0.0;
    nd->com_x = cx;
    nd->com_y = cy;
    nd->child[0] = nd->child[1] = nd->child[2] = nd->child[3] = -1;
    nd->body = NODE_EMPTY;
    return t->count++;
}

static inline int quadrant(const Node *nd, double x, double y)
{
    return (x >= nd->cx) | ((y >= nd->cy) << 1);
}

/* Children are created on demand, so empty quadrants cost nothing.
 * A child always gets a larger index than its parent (used by tree_mass). */
static int get_child(Tree *t, int node, int q)
{
    int c = t->nodes[node].child[q];
    if (c >= 0) return c;
    double h = 0.5 * t->nodes[node].half;
    double cx = t->nodes[node].cx + ((q & 1) ? h : -h);
    double cy = t->nodes[node].cy + ((q & 2) ? h : -h);
    c = new_node(t, cx, cy, h);
    t->nodes[node].child[q] = c;
    return c;
}

static void tree_insert(Tree *t, const Particle *p, int i)
{
    int node = 0, depth = 0;
    for (;;) {
        Node *nd = &t->nodes[node];

        if (nd->body == NODE_EMPTY) {                /* empty leaf: take it */
            nd->body = i;
            t->next[i] = -1;
            break;
        }
        if (nd->body >= 0) {                         /* occupied leaf */
            if (depth >= MAX_DEPTH) {                /* coincident (or nearly): chain, don't recurse */
                t->next[i] = nd->body;
                nd->body = i;
                t->chained++;
                break;
            }
            int old = nd->body;                      /* split: push the resident particle down */
            nd->body = NODE_INTERNAL;
            int c = get_child(t, node, quadrant(nd, p[old].x, p[old].y));
            t->nodes[c].body = old;                  /* nd may be stale after get_child */
        }
        node = get_child(t, node, quadrant(&t->nodes[node], p[i].x, p[i].y));
        depth++;
    }
    if (depth > t->depth) t->depth = depth;
}

/* Mass and center of mass, bottom-up. Children have larger indices than their
 * parent, so one reverse sweep over the array visits children first. */
static void tree_mass(Tree *t, const Particle *p)
{
    for (int k = t->count - 1; k >= 0; k--) {
        Node *nd = &t->nodes[k];
        double m = 0.0, mx = 0.0, my = 0.0;
        if (nd->body >= 0) {
            for (int j = nd->body; j >= 0; j = t->next[j]) {
                m += p[j].mass;
                mx += p[j].mass * p[j].x;
                my += p[j].mass * p[j].y;
            }
        } else if (nd->body == NODE_INTERNAL) {
            for (int c = 0; c < 4; c++) {
                int ch = nd->child[c];
                if (ch < 0) continue;
                double cm = t->nodes[ch].mass;
                m += cm;
                mx += cm * t->nodes[ch].com_x;
                my += cm * t->nodes[ch].com_y;
            }
        }
        nd->mass = m;
        if (m > 0.0) {
            nd->com_x = mx / m;
            nd->com_y = my / m;
        }
    }
}

void tree_build(Tree *t, const Particle *p, int n)
{
    if (n > t->next_cap) {
        free(t->next);
        t->next = (int *)xmalloc((size_t)n * sizeof(int));
        t->next_cap = n;
    }

    /* Root sized to the bounding box every step, so no particle is ever outside it. */
    double xmin = p[0].x, xmax = p[0].x, ymin = p[0].y, ymax = p[0].y;
    for (int i = 1; i < n; i++) {
        xmin = fmin(xmin, p[i].x);
        xmax = fmax(xmax, p[i].x);
        ymin = fmin(ymin, p[i].y);
        ymax = fmax(ymax, p[i].y);
    }
    double half = 0.5 * fmax(xmax - xmin, ymax - ymin);
    half = (half > 0.0) ? half * (1.0 + 1e-12) : 1.0;

    t->count = 0;
    t->depth = 0;
    t->chained = 0;
    new_node(t, 0.5 * (xmin + xmax), 0.5 * (ymin + ymax), half);
    for (int i = 0; i < n; i++) tree_insert(t, p, i);
    tree_mass(t, p);
}

/* Particles in depth-first leaf order: neighbors in this order are neighbors
 * in space, so they take similar paths through the tree (cache locality on the
 * CPU, less warp divergence on the GPU). */
void tree_body_order(const Tree *t, int n, int *order)
{
    int stack[BH_STACK_SIZE];
    int sp = 0, k = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const Node *nd = &t->nodes[stack[--sp]];
        if (nd->body >= 0) {
            for (int j = nd->body; j >= 0; j = t->next[j]) order[k++] = j;
        } else if (nd->body == NODE_INTERNAL) {
            for (int c = 3; c >= 0; c--)
                if (nd->child[c] >= 0) stack[sp++] = nd->child[c];
        }
    }
    if (k != n) {
        fprintf(stderr, "tree_body_order: visited %d of %d particles\n", k, n);
        exit(EXIT_FAILURE);
    }
}

/* ------------------------------------------------------------------ */
/* physics                                                            */
/* ------------------------------------------------------------------ */

void accel_bh(const Tree *t, const Particle *p, int n, const int *order,
              double theta, double eps, Vec2 *acc, int threads)
{
    const double theta2 = theta * theta, eps2 = eps * eps;
    /* dynamic: particles in dense regions open many more cells */
    #pragma omp parallel for schedule(dynamic, 64) num_threads(threads)
    for (int k = 0; k < n; k++) {
        int i = order ? order[k] : k;
        bh_accel(t->nodes, t->next, p, i, theta2, eps2, &acc[i].x, &acc[i].y);
    }
}

/* O(N^2) reference with the same softening. */
void accel_direct(const Particle *p, int n, double eps, Vec2 *acc, int threads)
{
    const double eps2 = eps * eps;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int i = 0; i < n; i++) {
        double ax = 0.0, ay = 0.0;
        for (int j = 0; j < n; j++) {
            if (j == i) continue;
            double dx = p[j].x - p[i].x, dy = p[j].y - p[i].y;
            double r2 = dx * dx + dy * dy + eps2;
            double s = G_CONST * p[j].mass / (r2 * sqrt(r2));
            ax += s * dx;
            ay += s * dy;
        }
        acc[i].x = ax;
        acc[i].y = ay;
    }
}

void kick(Particle *p, const Vec2 *acc, int n, double h, int threads)
{
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int i = 0; i < n; i++) {
        p[i].vx += acc[i].x * h;
        p[i].vy += acc[i].y * h;
    }
}

void drift(Particle *p, int n, double h, int threads)
{
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int i = 0; i < n; i++) {
        p[i].x += p[i].vx * h;
        p[i].y += p[i].vy * h;
    }
}

/* Kinetic + softened potential energy (O(N^2); used only for validation). */
double total_energy(const Particle *p, int n, double eps, int threads)
{
    const double eps2 = eps * eps;
    double ke = 0.0, pe = 0.0;
    #pragma omp parallel for schedule(dynamic, 64) reduction(+ : ke, pe) num_threads(threads)
    for (int i = 0; i < n; i++) {
        ke += 0.5 * p[i].mass * (p[i].vx * p[i].vx + p[i].vy * p[i].vy);
        for (int j = i + 1; j < n; j++) {
            double dx = p[j].x - p[i].x, dy = p[j].y - p[i].y;
            pe -= G_CONST * p[i].mass * p[j].mass / sqrt(dx * dx + dy * dy + eps2);
        }
    }
    return ke + pe;
}
