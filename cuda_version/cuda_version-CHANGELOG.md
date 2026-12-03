# Changelog: cuda_version

## 2.0.0 (2026-11-27)

Fixes to the CUDA Barnes-Hut simulation. The structure is unchanged: the CPU builds the
quadtree with `insert`/`subdivide` each step, and the GPU runs `calculate_force_kernel` and
`update_positions_kernel`. `./nbody --validate` checks the GPU against the CPU.

### Fixed: CUDA-specific

- **Only the root node was copied to the GPU.** `cudaMemcpy(d_root, root, sizeof(Node), ...)`
  copied one struct whose `nw`/`ne`/`sw`/`se` fields held host addresses, which device code
  dereferenced whenever a thread opened the root. The new `flatten_tree` copies the whole tree,
  depth-first, into a `FlatNode` array with integer child indices, and that array goes to the GPU.
- **The self-interaction check could never match.** `node->external != particle` compared a
  host address with a device address. Particles are now compared by index.
- **Recursion in device code.** `calculate_force` was a recursive `__device__` function
  (ptxas: "stack size cannot be statically determined"), which risks overflowing the small
  per-thread stack on a deep tree. It is now iterative with a fixed stack of 608 bytes per thread.
- **No error checking.** No CUDA call or kernel launch was checked, so a failed kernel left
  every later call failing while the program still printed timings. Every call is now wrapped
  in `CUDA_CHECK`, with `cudaGetLastError()` after each launch and a synchronize that surfaces
  errors raised inside kernels.
- **The CPU timer had 128-second resolution.** `GET_TIME` returns seconds since 1970 (about
  1.8×10⁹) and the result was stored in a `float`, which can only represent multiples of 128
  at that size, so "Elapsed time" was meaningless. Host phases are timed with
  `std::chrono::steady_clock` in `double`; GPU phases with CUDA events.
- **`cudaMalloc`/`cudaFree` every step.** Both are slow and synchronize with the GPU, and the
  root was also copied back to the host every step for no reason. Device buffers are now
  allocated once; the node buffer grows only when the tree outgrows it. Particles stay on the
  GPU, and only their updated positions come back each step for the next tree build.
- **Did not build from a clean clone.** `nbody.h` included `timer.h`, which existed only in
  `c_version/`. The CUDA version no longer needs it.

### Fixed: shared with c_version

These bugs were in the tree and force code that both versions shared; see
`c_version/CHANGELOG.md` for details.

- Root cell had size 1, so nearly every particle was approximated by the root alone.
- Cells approximated at their geometric center instead of their center of mass.
- Forces overwritten (`=`) instead of summed (`+=`).
- A cell containing the particle could be approximated, pulling it toward its own mass.
- No softening (unbounded force for close particles, division by zero for coincident ones).
- Time step was the loop counter instead of a constant.
- Coincident particles recursed forever (now capped at `MAX_DEPTH`, extra particles chained).
- Particles outside the fixed root box were dropped (root now sized to the bounding box).
- Unphysical, unreproducible initial conditions (now a seeded rotating disk, same as
  c_version).

### Changed

- Thread `k` handles particle `order[k]`, where `order` lists particles in depth-first tree
  order, so the threads of a warp follow similar paths through the tree (less divergence).
  `--no-order` runs threads in index order for comparison; results must be identical.
- `calculate_force` is `__host__ __device__`, so the CPU can run the identical code.
- `update_positions_kernel` is unchanged apart from receiving a constant time step.
- Particle count, step count and seed come from the command line instead of being hardcoded.

### Added

- `--validate`: GPU vs CPU on the same tree and theta, plus theta = 0 vs the exact O(N²) sum
  for a rotating disk, 6 coincident particles, and one particle far outside the box.
- Per-phase timing: tree build, flatten, host-to-device copy, force kernel, update kernel,
  device-to-host copy.
- `--block=N` to set the thread block size.
- `Makefile` (`make`, or `make NVARCH=-arch=sm_XY` for older nvcc).
