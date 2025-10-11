"""
This utility module provides the core components for an N-body simulation
using a quadtree and the Barnes-Hut algorithm.
"""

from __future__ import annotations
from typing import List, Optional, Final

import numpy as np
import numpy.typing as npt

# --- Simulation Constants ---

# Type alias for a 2D vector for clarity in type hints.
Vector2D = npt.NDArray[np.float64]

# Using Final from typing to indicate these are constants.
UNI_GRAV_CONST: Final[float] = 6.67408e-11  # m^3 kg^-1 s^-2
THETA_THRESHOLD: Final[float] = 0.5  # Barnes-Hut approximation threshold
X_LIMIT: Final[int] = 100
Y_LIMIT: Final[int] = 100


# --- Helper Functions ---

def grav_force(m1: float, m2: float, r: float) -> float:
    """Calculates the gravitational force magnitude between two masses."""
    return (UNI_GRAV_CONST * m1 * m2) / (r**2)


def eucl_dist(p1: Vector2D, p2: Vector2D) -> float:
    """Calculates the Euclidean distance between two 2D points."""
    return np.linalg.norm(p1 - p2)


# --- Quadtree and Particle Structures ---

class Particle:
    """Represents a single body in the simulation."""

    def __init__(
        self, mass: float, position: Vector2D, angular_velocity: float
    ) -> None:
        self.mass: float = mass
        self.position: Vector2D = position
        self.force: Vector2D = np.zeros(2, dtype=np.float64)
        # Initial velocity is tangential to the center.
        self.velocity: Vector2D = np.array(
            [-angular_velocity * position[1], angular_velocity * position[0]],
            dtype=np.float64,
        )


class Node:
    """Represents a node in the quadtree, which can be a leaf or internal."""

    def __init__(self, center: Vector2D, size: float) -> None:
        self.center: Vector2D = center
        self.size: float = size  # The width/height of the node's bounding box
        self.children: List[Optional[Node]] = [None] * 4
        self.external_particle: Optional[Particle] = None
        self.total_mass: float = 0.0
        self.center_of_mass: Vector2D = np.zeros(2, dtype=np.float64)

    def insert(self, particle: Particle) -> None:
        """Inserts a particle into the quadtree, subdividing if necessary."""
        if self.external_particle is None and not any(self.children):
            # Node is empty, place particle here.
            self.external_particle = particle
        else:
            if not any(self.children):
                # Node is an external leaf, needs to become internal.
                self.subdivide()
                # Re-insert the original particle into the correct child.
                self.get_quadrant(self.external_particle).insert(self.external_particle)
                self.external_particle = None

            # Insert the new particle into the correct child.
            self.get_quadrant(particle).insert(particle)
        
        # Update the node's mass and center of mass.
        self.update_mass(particle)

    def update_mass(self, particle: Particle) -> None:
        """Updates the node's total mass and center of mass."""
        new_total_mass = self.total_mass + particle.mass
        # Weighted average to find the new center of mass.
        self.center_of_mass = (self.center_of_mass * self.total_mass + particle.position * particle.mass) / new_total_mass
        self.total_mass = new_total_mass

    def get_quadrant(self, particle: Particle) -> Node:
        """Determines which child quadrant a particle belongs to."""
        px, py = particle.position
        cx, cy = self.center
        if px <= cx and py <= cy:
            return self.children[0]  # Southwest
        elif px > cx and py <= cy:
            return self.children[1]  # Southeast
        elif px <= cx and py > cy:
            return self.children[2]  # Northwest
        else:
            return self.children[3]  # Northeast

    def subdivide(self) -> None:
        """Creates four children nodes for the current node."""
        half_size = self.size / 2.0
        quarter_size = self.size / 4.0
        cx, cy = self.center
        centers = [
            (cx - quarter_size, cy - quarter_size),  # Southwest
            (cx + quarter_size, cy - quarter_size),  # Southeast
            (cx - quarter_size, cy + quarter_size),  # Northwest
            (cx + quarter_size, cy + quarter_size),  # Northeast
        ]
        self.children = [Node(np.array(c), half_size) for c in centers]


# --- Simulation Logic ---

def generate_random_particles(num_particles: int) -> List[Particle]:
    """Creates a list of particles with one massive central body."""
    particles: List[Particle] = []
    
    # Create the central, massive body.
    center_pos = np.array([X_LIMIT / 2, Y_LIMIT / 2], dtype=np.float64)
    center_mass = 1.0e12  # Increased mass for a more stable system
    particles.append(Particle(center_mass, center_pos, 0.0))

    # Create the orbiting bodies.
    for _ in range(num_particles - 1):
        angle = np.random.uniform(0, 2 * np.pi)
        radius = np.random.uniform(X_LIMIT / 4, X_LIMIT / 2.2)
        pos = center_pos + np.array([radius * np.cos(angle), radius * np.sin(angle)])
        dist_from_center = eucl_dist(pos, center_pos)
        
        # Calculate stable orbital velocity.
        orbital_v = np.sqrt((UNI_GRAV_CONST * center_mass) / dist_from_center)
        angular_velocity = orbital_v / dist_from_center
        
        mass = np.random.uniform(1e3, 5e3)
        particles.append(Particle(mass, pos, angular_velocity))
        
    return particles


def update_forces(particles: List[Particle], root: Node) -> None:
    """Resets and recalculates the force on every particle."""
    for particle in particles:
        particle.force.fill(0)  # More efficient than creating a new array
        calculate_force(particle, root)


def calculate_force(particle: Particle, node: Node) -> None:
    """Recursively calculates the force exerted on a particle by the tree."""
    is_external = node.external_particle is not None
    
    if is_external:
        # Node is a leaf node.
        if node.external_particle is not particle:
            d = eucl_dist(node.external_particle.position, particle.position)
            if d > 1e-6:  # Avoid division by zero
                f = grav_force(node.total_mass, particle.mass, d)
                direction = (node.external_particle.position - particle.position) / d
                particle.force += f * direction
    else:
        # Node is an internal node.
        d = eucl_dist(node.center_of_mass, particle.position)
        if d > 1e-6:
            if (node.size / d) < THETA_THRESHOLD:
                # Node is far enough away to be approximated as a single body.
                f = grav_force(node.total_mass, particle.mass, d)
                direction = (node.center_of_mass - particle.position) / d
                particle.force += f * direction
            else:
                # Node is too close, traverse its children.
                for child in node.children:
                    if child and child.total_mass > 0:
                        calculate_force(particle, child)


def update_positions(particles: List[Particle], time_step: float) -> None:
    """Updates the velocity and position of all particles for one timestep."""
    for particle in particles:
        acceleration = particle.force / particle.mass  # F=ma
        particle.velocity += acceleration * time_step
        particle.position += particle.velocity * time_step
