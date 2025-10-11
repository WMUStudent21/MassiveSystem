"""
This script runs a particle simulation, providing options for either
a dry run (console output) or a live visualization.
"""
from typing import List, Tuple

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.collections import PathCollection

from utils import (
    Node,
    Particle,
    generate_random_particles,
    print_tree,
    update_forces,
    update_positions,
    x_limit,
    y_limit,
)

# --- Main Simulation Functions ---

def visualizer(num_particles: int) -> None:
    """
    Initializes and displays a real-time matplotlib visualization of the
    particle simulation.

    Args:
        num_particles: The number of particles to simulate.
    """
    particles: List[Particle] = generate_random_particles(num_particles)
    root: Node = Node(np.array([x_limit / 2, y_limit / 2]), x_limit)

    # Insert all particles into the quadtree
    for particle in particles:
        root.insert(particle)

    fig: Figure
    ax: Axes
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_xlim(0, x_limit)
    ax.set_ylim(0, y_limit)
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("black")
    fig.patch.set_facecolor("black")


    colors: List[str] = ["r" if p.mass >= 1000 else "b" for p in particles]
    positions = [[p.position[0], p.position[1]] for p in particles]

    scat: PathCollection = ax.scatter([pos[0] for pos in positions], [pos[1] for pos in positions], c=colors, s=2)

    def animate(frame_num: int) -> Tuple[PathCollection, ...]:
        """Core animation loop called on each frame."""
        update_forces(particles, root)
        update_positions(particles, frame_num)

        # Update particle positions for the scatter plot
        scat.set_offsets([[p.position[0], p.position[1]] for p in particles])

        return (scat,)

    # Create and display the animation
    anim = FuncAnimation(fig, animate, frames=1000, interval=10, blit=True)
    plt.show()


def dry_run(num_particles: int) -> None:
    """
    Runs the simulation for a fixed number of steps without visualization,
    printing the final state to the console.

    Args:
        num_particles: The number of particles to simulate.
    """
    particles: List[Particle] = generate_random_particles(num_particles)
    root: Node = Node(np.array([x_limit / 2, y_limit / 2]), x_limit)

    for particle in particles:
        root.insert(particle)

    num_steps = 100
    for timestep in range(num_steps):
        update_forces(particles, root)
        update_positions(particles, timestep)

    print_tree(root, particles)
    for p in particles:
        print(p.position)


# --- Script Entry Point ---

if __name__ == "__main__":
    try:
        particle_count = int(input("Enter number of particles: "))
        if particle_count <= 0:
            print("Please enter a positive number.")
        else:
            visualizer(particle_count)
            # To run without graphics, comment out visualizer() and uncomment below:
            # dry_run(particle_count)
    except ValueError:
        print("Invalid input. Please enter a whole number.")
