"""
optimizer.py  —  Particle Swarm Optimizer for L2 Halo Constellation Design

"""

import copy
import numpy as np
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import os, json
from scipy.stats import qmc

class ParticleSwarmOptimizer:
    def __init__(self, n_particles, n_dims, bounds,
                 inertia_weight=0.5, cognitive_weight=1.0, social_weight=1.0,
                 seed=1):
        """
        Parameters
        ----------
        n_particles     : number of particles in the swarm
        n_dims          : dimensionality of the search space
        bounds          : list of (min, max) tuples, one per dimension
        inertia_weight  : w  — how much of the old velocity to keep
        cognitive_weight: c1 — pull toward personal best
        social_weight   : c2 — pull toward global best
        seed            : random seed for reproducibility
        """
        self.seed = seed
        np.random.seed(seed)

        self.n_particles      = n_particles
        self.n_dims           = n_dims
        self.bounds           = bounds
        self.inertia_weight   = inertia_weight
        self.cognitive_weight = cognitive_weight
        self.social_weight    = social_weight
        self.history = [] # to store optimization history if needed

        lo = np.array([b[0] for b in bounds])
        hi = np.array([b[1] for b in bounds])

        # initialise positions uniformly inside bounds, velocities small
        #self.positions  = np.random.uniform(lo, hi, size=(n_particles, n_dims))
        sampler = qmc.LatinHypercube(d=n_dims)
        sample = sampler.random(n=n_particles)
        self.positions  = qmc.scale(sample, lo, hi)
        self.velocities = np.random.uniform(-(hi - lo), (hi - lo), size=(n_particles, n_dims)) * 0.1

        # personal bests
        self.personal_best_positions = np.copy(self.positions)
        self.personal_best_scores    = np.full(n_particles, np.inf)

        # global best
        self.global_best_position = None
        self.global_best_score    = np.inf

    def optimize(self, objective_fn, n_iterations, print_progress=False):
        """
        Run the PSO.
 
        Parameters
        ----------
        objective_function : callable (position: np.ndarray) -> float
            The function to minimise.
        n_iterations       : number of PSO iterations
        print_progress     : print best score each iteration if True
 
        Returns
        -------
        best_position : np.ndarray  — best particle position found
        best_score    : float       — corresponding objective value
        """
        np.random.seed(self.seed)

        lo = np.array([b[0] for b in self.bounds])
        hi = np.array([b[1] for b in self.bounds])

        with Pool(cpu_count()) as pool:
            for iteration in range(n_iterations):
                scores = list(tqdm(pool.imap(objective_fn, self.positions), 
                                   total=self.n_particles, 
                                   desc=f"Iteration {iteration+1}"))
                #scores = pool.map(objective_fn, self.positions)

                # --- evaluate & update personal / global bests ---
                for i in range(self.n_particles):
                    score = scores[i]

                    if score < self.personal_best_scores[i]:
                        self.personal_best_scores[i]    = score
                        self.personal_best_positions[i] = copy.deepcopy(self.positions[i])
    
                    if self.personal_best_scores[i] < self.global_best_score:
                        self.global_best_score    = self.personal_best_scores[i]
                        self.global_best_position = copy.deepcopy(self.personal_best_positions[i])
                    
                    self.history.append((iteration, self.global_best_position.tolist(), float(self.global_best_score)))

                r1_iter = np.random.rand(self.n_particles, self.n_dims)
                r2_iter = np.random.rand(self.n_particles, self.n_dims)

                # --- update velocities & positions ---
                for i in range(self.n_particles):
                    r1 = r1_iter[i]
                    r2 = r2_iter[i]

                    cognitive = self.cognitive_weight * r1 * (self.personal_best_positions[i] - self.positions[i])
                    social    = self.social_weight    * r2 * (self.global_best_position       - self.positions[i])

                    self.velocities[i] = (self.inertia_weight * self.velocities[i] + cognitive + social)
    
                    self.positions[i] = np.clip(self.positions[i] + self.velocities[i], lo, hi)

                if print_progress:
                    print(f"Iter {iteration + 1:>4}/{n_iterations}  |  "f"Worst-Case PDOP = {self.global_best_score:.4f}")

        return self.global_best_position, self.global_best_score, self.history