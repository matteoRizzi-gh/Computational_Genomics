# File: utils.py

# utilities for a Mesa model simulating cell growth

import numpy as np # pyright: ignore[reportMissingImports]
from scipy.stats import ks_2samp, poisson # pyright: ignore[reportMissingImports]
import warnings
from collections import deque, Counter

# ============================
# UTILS FUNCTION
# ============================

from enum import IntEnum

class CellState(IntEnum):
    EMPTY = 0
    TYPE_A = 1
    TYPE_B = -1
    BARRIER = 2

# Moore neighborhood (8 directions, for square grids)
MOORE_OFFSETS = tuple((dr, dc) for dr in [-1, 0, 1] for dc in [-1, 0, 1] if not (dr == 0 and dc == 0))

# Hexagonal neighborhood (6 directions, with row parity)
HEX_ODD_ROW_OFFSETS = ((-1, 1), (0, 1), (-1, 0), (1, 0), (-1, -1), (0, -1))
HEX_EVEN_ROW_OFFSETS = ((0, 1), (1, 1), (-1, 0), (1, 0), (0, -1), (1, -1))

HEX_ODD_ROW_OFFSETS_K2 = ((-1, 2), (0, 2), (1, 2), 
                          (-2, 1), (1, 1),
                          (-2, 0), (2, 0),
                          (-2, -1), (1, -1),
                          (-1, -2), (1, -2), (0, -2))

HEX_EVEN_ROW_OFFSETS_K2 = ((-1, 2), (0, 2), (1, 2), 
                          (-1, 1), (2, 1),
                          (-2, 0), (2, 0),
                          (-1, -1), (2, -1),
                          (-1, -2), (1, -2), (0, -2))

class CombinedDistance:
    """
    A pickle-friendly distance calculator class for pyABC.
    
    Calculates a combined loss based on Moran's I matrices and the
    Kolmogorov-Smirnov (K-S) distance between clade size distributions.
    """
    def __init__(self, ks_weight: float = 1.0, fraction_weight: float = 0.5, nclades_weight: float = 0.5):
        """
        Initializes the distance calculator with weighting factors.

        Args:
            ks_weight (float): Weight for the K-S loss component.
            fraction_weight (float): Weight for the phenotype fraction loss component.
            nclades_weight (float): Weight for the number of clades loss component.
        """
        self.ks_weight = ks_weight
        self.fraction_weight = fraction_weight
        self.nclades_weight = nclades_weight

    def __call__(self, sim_results: dict, real_results: dict) -> float:
        """
        This method is called by pyABC with the required 2-argument signature.
        """
        # 1. Calculate the loss from the Moran's matrices
        morans_norm = np.linalg.norm(np.triu(np.ones((2,2))-(-np.ones((2,2))), k=0))
        moran_loss = np.linalg.norm(np.triu(real_results['Morans'] - sim_results['Morans'], k=0)) / morans_norm

        moran_k2_loss = np.linalg.norm(np.triu(real_results['Morans_k2'] - sim_results['Morans_k2'], k=0)) / morans_norm

        # 2. Calculate the loss from the K-S test
        ks_d_statistics = []
        component_keys = [key for key in real_results if key.startswith('ComponentSizes_')]

        for key in component_keys:
            if key not in sim_results:
                d_statistic = 1.0
            else:
                real_sizes = real_results[key]
                sim_sizes = sim_results[key]
                
                if len(real_sizes) == 0 or len(sim_sizes) == 0:
                    d_statistic = 0.0 if len(real_sizes) == 0 and len(sim_sizes) == 0 else 1.0
                else:
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", message="ks_2samp: Exact calculation unsuccessful", category=RuntimeWarning)
                        d_statistic, _ = ks_2samp(real_sizes, sim_sizes)
            
            ks_d_statistics.append(d_statistic)

        ks_loss = np.mean(ks_d_statistics) if ks_d_statistics else 0.0

        frac_loss = fraction_loss(sim_results, real_results)

        nclades_loss = poisson_nclades_loss(sim_results, real_results)

        # 3. Combine the losses using the weights stored in the instance
        total_loss = (moran_loss + moran_k2_loss +
                      self.ks_weight * ks_loss +
                      self.fraction_weight * frac_loss +
                      self.nclades_weight * nclades_loss)

        return total_loss

def _format_results(morans_matrix, morans_k2, component_sizes_dict, phenotype_counts, n_clades_dict):
    """
    Format spatial statistics results into a standardized dictionary structure.

    This function combines Moran's I statistics matrix, component sizes for different phenotypes,
    phenotype counts, and the number of clades into a single results dictionary for easier
    handling and analysis.

    Parameters
    ----------
    morans_matrix : numpy.ndarray
        Matrix containing Moran's I spatial autocorrelation statistics.
    component_sizes_dict : dict
        Dictionary mapping phenotype names to lists of component sizes.
        Each key is a phenotype identifier and each value is a list of integers
        rappresenting the sizes of connected components for that phenotype.
    phenotype_counts : dict
        Dictionary mapping phenotype names to the counts of each phenotype.
    n_clades_dict : dict
        Dictionary mapping phenotype names to the number of clades for each phenotype.

    Returns
    -------
    dict
        A dictionary with the following structure:
        - 'Morans': The input Moran's I statistics matrix
        - 'TotalCounts': The total count of all phenotypes combined.
        - 'ComponentSizes_{phenotype}': numpy array of component sizes for each phenotype,
          where {phenotype} is replaced with the actual phenotype name from the input dictionary.
        - 'PhenotypeCounts_{phenotype}': The count of each phenotype.
        - 'NClades_{phenotype}': The number of clades for each phenotype.
    """

    results = {'Morans': morans_matrix, 'Morans_k2': morans_k2, 'TotalCounts': sum(phenotype_counts.values())}

    for phenotype, sizes_list in component_sizes_dict.items():
        key_name = f"ComponentSizes_{phenotype}"
        results[key_name] = np.array(sizes_list, dtype=int)
    for phenotype, count in phenotype_counts.items():
        key_name = f"PhenotypeCounts_{phenotype}"
        results[key_name] = count
    for phenotype, n_clades in n_clades_dict.items():
        key_name = f"NClades_{phenotype}"
        results[key_name] = n_clades
    return results

def calculate_moran_matrix(state_array, roi=None, grid_type='hex', order=1):
    """
    Calcola la "Matrice di Moran" 2x2 per una griglia, supportando topologie
    esagonali ('hex') e di Moore ('moore').
    """
    if roi:
        x_min, y_min, x_max, y_max = roi
        grid = state_array[x_min:x_max, y_min:y_max]
    else:
        grid = state_array

    if order != 1 and order != 2:
        raise ValueError("Order must be 1 or 2.")

    active_cell_types = [CellState.TYPE_A.value, CellState.TYPE_B.value]
    rows, cols = np.where(np.isin(grid, active_cell_types))
    all_values = grid[rows, cols]
    
    if len(all_values) < 2:
        return np.array([[1.0, -1.0], [-1.0, 1.0]])

    values_A = (all_values == CellState.TYPE_A.value).astype(float)
    values_B = (all_values == CellState.TYPE_B.value).astype(float)

    if np.sum(values_A) == 0 or np.sum(values_B) == 0:
        return np.zeros((2, 2))

    n = len(all_values)
    dev_A, dev_B = values_A - np.mean(values_A), values_B - np.mean(values_B)
    var_A, var_B = np.sum(dev_A**2), np.sum(dev_B**2)
    if var_A == 0 or var_B == 0:
        return np.zeros((2, 2))

    coords_to_idx = { (r, c): i for i, (r, c) in enumerate(zip(rows, cols)) }
    num_AA, num_BB, num_AB, num_BA = 0.0, 0.0, 0.0, 0.0
    sum_of_weights = 0.0

    # Neighbors' weights conditional on grid_type
    for i in range(n):
        r, c = rows[i], cols[i]

        # Choose the correct offset set based on topology
        if grid_type == 'hex':
            if order == 1:
                offsets = HEX_EVEN_ROW_OFFSETS if r % 2 == 0 else HEX_ODD_ROW_OFFSETS
            elif order == 2:
                offsets = HEX_EVEN_ROW_OFFSETS_K2 if r % 2 == 0 else HEX_ODD_ROW_OFFSETS_K2
        elif grid_type == 'moore':
            if order == 1:
                offsets = MOORE_OFFSETS
            elif order == 2:
                raise ValueError("Order 2 not supported for Moore neighborhood.")
        else:
            raise ValueError(f"Grid type not supported: {grid_type}")

        for dr, dc in offsets:
            neighbor_coord = (r + dr, c + dc)
            if neighbor_coord in coords_to_idx:
                j = coords_to_idx[neighbor_coord]
                num_AA += dev_A[i] * dev_A[j]
                num_BB += dev_B[i] * dev_B[j]
                num_AB += dev_A[i] * dev_B[j]
                num_BA += dev_B[i] * dev_A[j]
                sum_of_weights += 1

    if sum_of_weights == 0:
        return np.zeros((2, 2))

    scale = n / sum_of_weights
    I_AA = scale * (num_AA / var_A)
    I_BB = scale * (num_BB / var_B)
    bivariate_denom = np.sqrt(var_A * var_B)
    I_AB = scale * (num_AB / bivariate_denom)
    I_BA = scale * (num_BA / bivariate_denom)
    
    return np.array([[I_AA, I_AB], [I_BA, I_BB]])

def clades_statistics(state_array: np.ndarray, n_exclude=1, grid_type='hex'):
    """
    Analizza i componenti connessi (clades) supportando topologie
    esagonali ('hex') e di Moore ('moore').
    """
    if not isinstance(state_array, np.ndarray):
        raise TypeError("Input must be a NumPy array.")

    rows, cols = state_array.shape
    visited = np.zeros_like(state_array, dtype=bool)

    
    phenotype_labels = np.unique(state_array[
        (state_array != CellState.BARRIER.value) & (state_array != CellState.EMPTY.value)
    ]).tolist()

    component_sizes = {label: [] for label in phenotype_labels}

    for r in range(rows):
        for c in range(cols):
            cell_value = state_array[r, c]

            if cell_value in phenotype_labels and not visited[r, c]:
                component_size = 0
                current_category = cell_value
                q = deque([(r, c)])
                visited[r, c] = True

                while q:
                    curr_r, curr_c = q.popleft()
                    component_size += 1

                    if grid_type == 'hex':
                        offsets = HEX_ODD_ROW_OFFSETS if curr_r % 2 != 0 else HEX_EVEN_ROW_OFFSETS
                    elif grid_type == 'moore':
                        offsets = MOORE_OFFSETS
                    else:
                        raise ValueError(f"Grid type not supported: {grid_type}")

                    for dr, dc in offsets:
                        next_r, next_c = curr_r + dr, curr_c + dc
                        if 0 <= next_r < rows and 0 <= next_c < cols:
                            if not visited[next_r, next_c] and \
                               state_array[next_r, next_c] == current_category:
                                visited[next_r, next_c] = True
                                q.append((next_r, next_c))

                if component_size > n_exclude:
                    component_sizes[current_category].append(component_size)

    # These operations should only be performed at the end, outside the main loops
    n_clades = {key: len(val) for key, val in component_sizes.items()}
    clades_distribution = {key: dict(Counter(val)) for key, val in component_sizes.items()}

    return component_sizes, n_clades, clades_distribution

def calculate_phenotype_counts(state_array):
    """Calcola i counts per la griglia esagonale"""
    unique, counts = np.unique(state_array, return_counts=True)

    # Keep only relevant phenotypes
    mask = (unique != CellState.BARRIER.value) & (unique != CellState.EMPTY.value)

    filtered_phenotypes = unique[mask]
    filtered_counts = counts[mask]

    return dict(zip(filtered_phenotypes, filtered_counts))

def fraction_loss(sim_results: dict, real_results: dict):
    """
    Computes L1 loss for 2 phenotypes, handling missing keys and zero totals.

    - If a phenotype key is missing, its count is assumed to be 0.
    - If TotalCounts is 0, the fraction is treated as 0 to avoid division by zero.
    """
    # Safely get total counts, defaulting to a non-zero number to avoid
    # ZeroDivisionError in the next step, but we will handle the logic.
    real_total = real_results.get('TotalCounts', 0)
    sim_total = sim_results.get('TotalCounts', 0)

    # Safely get phenotype counts, defaulting to 0 if the key does not exist.
    real_count_1 = real_results.get('PhenotypeCounts_1', 0)
    sim_count_1 = sim_results.get('PhenotypeCounts_1', 0)
    
    # Calculate fractions, handling the case where the total is 0.
    real_frac_1 = 0 if real_total == 0 else real_count_1 / real_total
    sim_frac_1 = 0 if sim_total == 0 else sim_count_1 / sim_total

    # Absolute difference (L1 Norm)
    return (real_frac_1 - sim_frac_1)**2

def poisson_nclades_loss(sim_results: dict, real_results: dict) -> float:
    """
    Calculates a loss based on the number of clades using the
    negative log-probability of a Poisson distribution.

    This function treats the simulated number of clades as the mean (lambda)
    of a Poisson distribution and calculates the negative log-probability
    of observing the real number of clades from that distribution.

    A higher value indicates a larger, more improbable difference.
    """
    losses = []
    # Find all n_clades keys (e.g., 'NClades_1', 'NClades_-1')
    clade_count_keys = [key for key in real_results if key.startswith('NClades_')]

    for key in clade_count_keys:
        # k is the observed number of clades from the real data
        k = real_results[key]

        # Check if the simulation produced this phenotype at all
        if key not in sim_results:
            # High penalty if sim is missing a phenotype present in real data
            losses.append(100.0) 
            continue
            
        # lambda is the expected number of clades, taken from the simulation
        lambda_ = sim_results[key]
        
        # A lambda of 0 is valid, poisson.logpmf handles it correctly.
        # It returns -inf if k > 0, which becomes a large positive loss.
        # It returns 0 if k == 0 (log(1)), which is a zero loss (perfect match).
        
        # Calculate the log of the Probability Mass Function (PMF).
        # Using logpmf is more numerically stable than log(pmf(...)).
        log_prob = poisson.logpmf(k, lambda_)
        
        # The loss is the *negative* log probability.
        # A low probability (bad match) gives a high negative log (high loss).
        losses.append(-log_prob)

    # Return the average loss across all tracked phenotypes
    return np.mean(losses) if losses else 0.0