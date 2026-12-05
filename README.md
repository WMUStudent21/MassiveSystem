# N-Body Simulation with Barnes-Hut Algorithm: A Performance Study

<p align="center">
  <img src="docs/nbody.gif" alt="Barnes-Hut simulation of 10,000 particles" width="480">
  <br><em>10,000 particles, C/OpenMP version (θ = 0.5), 2,000 steps</em>
   <br>rendered from the C simulation's output
</p>

## Overview

This project implements the Barnes-Hut algorithm for simulating 2D N-body gravitational interactions. The goal is to explore performance improvements by moving the simulation from a high-level prototype in Python, to C with OpenMP for multi-core parallelism, and finally to CUDA for GPU acceleration.

The N-body problem predicts the motion of a group of objects interacting gravitationally. Computed directly, every particle interacts with every other one, which costs O(N²) per step. Barnes-Hut reduces this to O(N log N) by placing particles in a quadtree and treating a distant group of particles as a single particle at the group's center of mass.

## Features

* **Barnes-Hut algorithm:** a quadtree approximates gravitational forces; the opening angle θ trades accuracy for speed (θ = 0 gives the exact direct sum).
* **Three implementations:**
    * **Python:** a prototype for algorithm development.
    * **C with OpenMP:** shared-memory parallelism across CPU cores.
    * **CUDA:** force calculation and particle updates on an NVIDIA GPU.
* **Validation:** both the C and CUDA versions check their forces against an exact O(N²) reference, and the CUDA version checks the GPU against the CPU.
* **Per-phase timing:** benchmarks report where time goes (tree build, force calculation, memory transfers, integration).
* **Visualization:** an SDL2 viewer for the C version; Matplotlib animation for the Python version.

## Project structure

```text
├── python_version/         # Python implementation
│   ├── nbody.py            # Simulation with Matplotlib animation
│   └── utils.py            # Particle and Node classes, utility functions
├── c_version/              # C11 + OpenMP implementation
│   ├── nbody.h             # Data structures, parameters, force traversal
│   ├── nbody.c             # Tree build, OpenMP force and integration loops, initial conditions
│   ├── main.c              # Benchmark with per-phase timing
│   ├── validate.c          # Correctness checks against the exact O(N²) sum
│   ├── visual.c            # SDL2 viewer
│   ├── Makefile
│   └── CHANGELOG.md        # Bugs fixed in the 2.0 rewrite
├── cuda_version/           # CUDA implementation
│   ├── nbody.h             # Tree build and flattening (CPU), force function (CPU and GPU), kernels
│   ├── nbody.cu            # GPU buffers, simulation loop, timing, --validate
│   ├── Makefile
│   └── CHANGELOG.md        # Bugs fixed in the 2.0 rewrite
├── run_all.sh              # Builds both versions, validates, benchmarks; writes results.txt
├── README.md
└── requirements.txt        # Python dependencies
```

## Quick start (Linux / WSL)

```bash
sudo apt install build-essential libsdl2-dev    # plus nvidia-cuda-toolkit for the CUDA version
bash run_all.sh                                  # build, validate and benchmark; output in results.txt
```

## Implementations

### 1. Python version

* **Description:** a high-level implementation for prototyping the algorithm.
* **Files:** `python_version/nbody.py`, `python_version/utils.py`
* **Characteristics:** handles up to approximately N = 1,000 particles.
* **Dependencies:** NumPy, Matplotlib (`pip install -r requirements.txt`)
* **To run:**
    ```bash
    cd python_version
    python nbody.py
    # Enter the number of particles when prompted
    ```

### 2. C version with OpenMP

* **Description:** a C11 implementation with OpenMP parallelizing the force calculation and particle updates across CPU cores.
* **How it works:**
    * The quadtree is stored in one array of nodes with integer child indices, reused every step. The root is sized to the bounding box of all particles, so no particle can leave the tree.
    * Center of mass is computed in one backward pass over the array: children are always created after their parents, so they are finished first.
    * Forces are computed by an iterative tree walk with an explicit stack. A cell is approximated by its center of mass when `size / distance < θ` and the particle is not inside it.
    * Particles move with leapfrog (kick-drift-kick) integration and a fixed time step.
    * Each particle's force is computed by one thread in a fixed order, so results are bitwise identical for any number of threads.
* **Characteristics:** tested up to N = 100,000 particles.
* **Dependencies:** GCC (or another C11 compiler with OpenMP), SDL2 for the viewer.
* **To compile and run:**
    ```bash
    cd c_version
    make                         # builds nbody and validate
    make visual                  # builds the SDL2 viewer

    ./validate 8 10000           # <threads> <particles>: correctness checks
    ./nbody 8 10000 200          # <threads> <particles> <steps> [seed]: benchmark
    ./visual 8 10000             # <threads> <particles>: Space pauses, Up/Down change speed, Esc quits
    ```
    Without `make`:
    ```bash
    gcc -std=c11 -O3 -march=native -Wall -Wextra -fopenmp -o nbody main.c nbody.c -lm
    ```

### 3. CUDA version

* **Description:** the force calculation and particle updates run on the GPU, one thread per particle.
* **How it works:** each step,
    1. the CPU builds the quadtree from the current positions with `insert()` / `subdivide()`;
    2. `flatten_tree()` copies it depth-first into an array of `FlatNode`s with integer child indices, since the GPU cannot follow CPU pointers;
    3. the flattened tree goes to the GPU, where `calculate_force_kernel` computes forces and `update_positions_kernel` moves the particles;
    4. the new positions come back to the CPU for the next tree build.

    Threads take particles in tree order, so the threads of a warp handle nearby particles and follow similar paths through the tree. The force function is `__host__ __device__`, so `--validate` runs the identical code on the CPU and compares.
* **Dependencies:** NVIDIA CUDA Toolkit (nvcc), an NVIDIA GPU.
* **To compile and run:**
    ```bash
    cd cuda_version
    make                                   # or: nvcc -O3 -arch=native -o nbody nbody.cu
    ./nbody 10000 200 --validate           # [particles] [steps] [seed] [--validate] [--no-order] [--block=N]
    ```
    With an older nvcc, replace `-arch=native` with your GPU's compute capability, e.g. `make NVARCH=-arch=sm_86`.

### Simulation parameters

Both C and CUDA versions use the same physics, so their results can be compared. Particles start as a rotating disk, in simulation units with G = 1 and a total mass of 10⁴. Defaults can be changed at compile time, e.g. `make clean && make DEFS="-DTHETA=0.7"`:

| Parameter | Default | Meaning |
|---|---|---|
| `THETA` | 0.5 | Opening angle; 0 = exact |
| `DT` | 0.25 | Time step |
| `SOFTENING` | 5.0 | Keeps forces finite for close particles |
| `MAX_DEPTH` | 48 | Tree depth limit; particles still sharing a cell there are grouped in one leaf |

## Validation

`c_version/validate` and `cuda_version/nbody --validate` check:

* **θ = 0 against the exact O(N²) sum.** No cell is approximated, so any lost or double-counted particle would show up immediately. Measured error: 4.3 × 10⁻¹⁵, i.e. rounding.
* **Error grows with θ**, roughly as θ², as expected for a center-of-mass approximation.
* **Edge cases:** several particles at the same position, and one particle far outside the initial region.
* **Determinism (C):** 1 thread and N threads give bitwise-identical results.
* **GPU vs CPU (CUDA):** the same force function on the same tree must agree to rounding.
* **Energy drift (C):** checks the integrator and time step.

## Performance

Accuracy and speed of the C version against the exact O(N²) sum, N = 10,000:

| θ | RMS force error | Speed vs exact sum |
|---|---|---|
| 0.0 | 4.3 × 10⁻¹⁵ | 0.2× (tree overhead, no approximation) |
| 0.3 | 4.9 × 10⁻³ | 9× faster |
| 0.5 | 1.6 × 10⁻² | 21× faster |
| 1.0 | 7.7 × 10⁻² | 56× faster |

OpenMP scaling: on a 2-core machine the force phase runs 1.8 to 1.9× faster on 2 threads. The tree build is serial and takes about 11% of single-thread time, which limits 8-thread speedup to about 4.5× (Amdahl's law); parallelizing the build is the next step.

GPU timings depend on the card; `run_all.sh` measures them, broken down into tree build, flatten, transfers, force kernel and update kernel.

## Changelog

Version 2.0 fixed correctness bugs in both the C and CUDA versions. The most significant:

* The root cell had size 1, so nearly every particle was approximated by the whole system as a single point.
* Cells were approximated at their geometric center instead of their center of mass.
* Forces were overwritten instead of summed.
* The time step was the loop counter, so it grew every step.
* CUDA: only the root node was copied to the GPU, so device code followed CPU pointers.

See [c_version/CHANGELOG.md](c_version/c_version-CHANGELOG.md) and [cuda_version/CHANGELOG.md](cuda_version/cuda_version-CHANGELOG.md) for the full lists.

## References

* J. Barnes and P. Hut, "A hierarchical O(N log N) force-calculation algorithm," *Nature* 324, 446–449 (1986).
