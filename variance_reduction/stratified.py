import numpy as np
from scipy.stats import norm

def get_stratified_normals(N_paths, seed=None):
    rng = np.random.default_rng(seed)
    u = (np.arange(N_paths) + rng.random(N_paths)) / N_paths
    return norm.ppf(u)

