# Changelog: c_version

## 2.0.0 (2026-11-27)

Rewrite of the C/OpenMP Barnes-Hut simulation. Every fix below is checked by `validate`.

### Fixed: physics and algorithm

- **Root cell had size 1, so the tree was almost never used.** The root was created with
  `create_node(x_limit/2, y_limit/2, 1, x_limit/2)` and each child got `size/4`. The opening
  test `size/d < THRESHOLD` passed at the root for any particle more than about 1.4 units from
  the center, so nearly every particle was pulled by the whole system as a single point. A
  cell's size is now its real width (2 × half-width), halving at each level.
- **Cells were approximated at their geometric center.** Center of mass was never computed,
  so far-away cells pulled toward the wrong point. Each node now stores its total mass and
  center of mass.
- **Forces were overwritten instead of summed.** Both branches of `calculate_force` assigned
  `force_x = ...`, so only the last cell visited counted. Contributions are now accumulated.
- **A particle could be pulled by its own mass.** A cell containing the particle could be
  approximated as a whole, mass included. Cells that contain the particle are now always
  opened, and at leaves the particle skips itself by index.
- **No softening.** `G·m·m/d²` grew without bound as two particles approached and divided by
  zero when they coincided. Plummer softening is applied to every interaction.
- **The time step was the loop counter.** `nbody.c` passed `time_step` (1, 2, 3, ...) and
  `main.c` passed `10*step`, so the step grew every iteration and the system blew apart. The
  step is now a constant `DT`.

### Fixed: robustness

- **Particles at the same position recursed forever.** Two coincident particles subdivided
  until the stack overflowed. The tree now stops at `MAX_DEPTH`; particles that still share a
  cell there are chained in one leaf.
- **Particles outside the initial box were silently dropped.** With a fixed [0, 1000]² root,
  a particle outside every child was not inserted anywhere, but its mass was still added to
  the parent. The root is now sized to the bounding box of all particles every step.

### Fixed: program

- **Command-line arguments were parsed as hexadecimal.** `strtol(argv[i], NULL, 16)` meant
  `10` threads was 16. Arguments are now base 10 and validated.
- **The benchmark did not compile.** `nbody.c` called `Get_args(argc, argv, &thread_count)`
  with 3 arguments against a 4-parameter signature, and the particle count and step count
  were hardcoded. Usage is now `./nbody <threads> <particles> <steps> [seed]`.
- **The SDL window froze.** There was no event loop, so the window stopped responding and
  could not be closed. `visual` now handles quit (Esc or close), pause (Space) and speed
  (Up/Down).
- **Initial conditions were not physical, and runs were not reproducible.** Velocities did
  not form a rotation, the "enclosed mass" was a running total in index order rather than the
  mass inside each radius, forces carried arbitrary scale factors (`k = 5e-4`, `7e-2`), and
  `srand(time(NULL))` changed every run. Particles now start as a rotating disk with circular
  velocities from the enclosed mass, in simulation units (G = 1, total mass 10⁴), seeded by a
  portable splitmix64 generator.

### Changed (performance and design, not bugs)

- Tree stored in one array with integer child indices and reused every step, instead of a
  `malloc` and `free` per node per step.
- Center of mass computed in one reverse sweep over the array (children always have larger
  indices than their parents), instead of recursion.
- Force traversal is iterative with an explicit, bounded stack.
- Leapfrog (kick-drift-kick) integration instead of semi-implicit Euler; energy error now
  falls roughly as DT².
- Accelerations written to a separate array, so threads computing forces never write to the
  cache lines other threads are reading positions from (no false sharing).
- Force loop uses `schedule(dynamic, 64)`, because particles in dense regions cost more.
- Particles processed in depth-first tree order for cache locality.
- `x*x` instead of `pow(x, 2)`; timing with `omp_get_wtime()` instead of `timer.h`.

### Added

- `validate`: Barnes-Hut vs the exact O(N²) sum over a sweep of theta, bitwise determinism
  across thread counts, coincident-particle and far-particle cases, and energy drift.
- Per-phase timing (tree build, force, integration) and a final checksum in `nbody`.
- `Makefile` with warnings enabled (`-Wall -Wextra -Wpedantic -Wshadow`).
