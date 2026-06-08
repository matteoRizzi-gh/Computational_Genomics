# File: tumor_simulation.py

# source code for a Mesa model simulating cell growth
"""
TODO:
- Consider only upper diagonal matrix for distance calculation. # DONE 
- Change distance calculation to use frobenius norm or other matrix distances more than the actual L2 norm. # DONE
- Find a way to count the number of clades in the tissue. (e.g. by building the graph and find the number of connected components of a certain type) # DONE
- Add selection probability to select an agent type more than another. # DONE
- Add a loss term for considering the clades size distribution. (e.g. Cumulative distribution difference KOLMOGOROV) # DONE
- Change starting point by considering the lateral dataframe portion as starting condition. # DONE
- Implement experiment on simulated data by adding option of considering Moore grid instead of hexagonal grid. # DONE
- Add a loss term for clades number. (e.g.logpoisson(n_true|n_sim) or lognegativebinomial(n_true|n_sim)) # DONE 
"""

from models import SwitchingGrowthModel
from utils import _format_results, calculate_moran_matrix, clades_statistics, calculate_phenotype_counts
import numpy as np

class SimulationModel:
    def __init__(self, dataframe=None, array=None, grid_type='hex', starting_side='right'):
        """
        Initializes the model with the configuration dataframe.
        """
        self.df = dataframe
        self.array = array
        self.grid_type = grid_type
        self.starting_side = starting_side

    def __call__(self, parameters):
        """
        This method will be called by pyABC.
        """
        full_params = {
            'p1': parameters['p1'],
            'p2': parameters['p2'],
            's': 0,
            'starting_side': self.starting_side,
            'grid_type': self.grid_type,
            'dataframe_config': self.df 
        }
        return run_simulation(full_params)
    
# ============================
# EXECUTION FUNCTION
# ============================

def run_simulation(params):

    grid_type = params.get('grid_type', 'hex')
    starting_side = params.get('starting_side', 'right')
    return_state_array = params.get('return_state_array', False)
    p1, p2, s, df_config = params['p1'], params['p2'], params['s'], params['dataframe_config']
    gif = params.get('gif', False)
    output_dir = params.get('output_dir', './')

    model = None

    if df_config is not None:

        df_config = params['dataframe_config'].copy()

        x_min = df_config['x'].min()
        x_max = df_config['x'].max()
        y_max = df_config['y'].max()
        y_min = df_config['y'].min()

        # Assign as starting condition the right-sided portion of the dataframe
        if starting_side == 'right':
            df_config.loc[(df_config['x'].between(x_max-2, x_max)) & 
                (df_config['y'].between(y_min, y_max)) & 
                (df_config['type'] == 0), 'type'] = df_config['phenotype']
        elif starting_side == 'left':
            df_config.loc[(df_config['x'].between(x_min, x_min+2)) & 
                (df_config['y'].between(y_min, y_max)) & 
                (df_config['type'] == 0), 'type'] = df_config['phenotype']
        elif starting_side == 'top':
            df_config.loc[(df_config['x'].between(x_min, x_max)) & 
                (df_config['y'].between(y_max-2, y_max)) & 
                (df_config['type'] == 0), 'type'] = df_config['phenotype']
        elif starting_side == 'bottom':
            df_config.loc[(df_config['x'].between(x_min, x_max)) & 
                (df_config['y'].between(y_min, y_min+2)) & 
                (df_config['type'] == 0), 'type'] = df_config['phenotype']
        else:
            raise ValueError(f"Invalid starting side: {starting_side}. Choose 'right', 'left', 'top', or 'bottom'.")

        steps = params.get('steps', len(df_config[df_config['type'] == 0]))

        width, height = df_config['y'].max() + 1, df_config['x'].max() + 1

        model = SwitchingGrowthModel(width=width, 
                                     height=height, 
                                     p1=p1, p2=p2, s=s, 
                                     dataframe_config=df_config, 
                                     grid_type=grid_type,
                                     seed=params.get('seed', None)
                                     )

    else:

        raise ValueError(f"No dataframe provided for initialization. Please provide a valid 'dataframe_config'.")

    for step in range(steps):
        model.step()
        if step % 10 == 0:
            if gif:
                im = model.get_state_array().T
                np.save(f"{output_dir}/frame_{step:04d}.npy", im)
        else: 
            pass
            
        if not model.frontier_p1 and not model.frontier_n1:
            break

    state_array = model.get_state_array().T
    morans_matrix = calculate_moran_matrix(state_array, grid_type=grid_type)
    morans_matrix_k2 = calculate_moran_matrix(state_array, grid_type=grid_type, order=2)
    component_sizes_dict, n_clades, _ = clades_statistics(state_array, grid_type=grid_type)
    counts = calculate_phenotype_counts(state_array)

    if return_state_array:
        return _format_results(morans_matrix, morans_matrix_k2, component_sizes_dict, counts, n_clades), state_array

    return _format_results(morans_matrix, morans_matrix_k2, component_sizes_dict, counts, n_clades)

def get_true_values(df_config, grid_type='hex'):

    real_state_array = df_config.pivot(
        index='x', 
        columns='y', 
        values='phenotype'
    ).fillna(2).astype(int).to_numpy()

    morans_matrix = calculate_moran_matrix(real_state_array, grid_type=grid_type)
    morans_matrix_k2 = calculate_moran_matrix(real_state_array, grid_type=grid_type, order=2)
    component_sizes_dict, n_clades, _ = clades_statistics(real_state_array, grid_type=grid_type)
    counts = calculate_phenotype_counts(real_state_array)

    return _format_results(morans_matrix, morans_matrix_k2, component_sizes_dict, counts, n_clades)

def plot_simulation(df, parameters, plot=True):

    import pandas as pd
    from matplotlib.lines import Line2D
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    r, state_array = run_simulation(parameters)

    keys = list(zip(df['x'], df['y']))
    values = [state_array[key] for key in keys]

    new_columns = {}
    new_columns['pred'] = values

    df = pd.concat([df, pd.DataFrame(new_columns)], axis=1)

    if plot:
        plt.figure(figsize=(10, 10), dpi=100)
        ax = plt.gca()
        ax.set_axisbelow(True)
        plt.grid(True, linestyle='--', alpha=0.5, linewidth=0.5)

        colors = ["#004D80", "#FFFFFF", "#99CCFF", "#7B7B7BFF"]

        cmap = ListedColormap(colors)

        if parameters['grid_type'] == 'hex':
            s=50
            marker = 'h'
        else:
            s = 70
            marker = 'o'

        x_plot = df['x_c'] if parameters['grid_type'] == 'hex' else df['x']

        plt.scatter(x_plot, df['y'], c=df['pred'], cmap=cmap, s=s, marker=marker, vmin=-1, vmax=2)

        # Create custom legend with hexagon markers
        phenotype_labels = ['Epithelial', 'EMPTY', 'Mesenchymal', 'MASKED']
        legend_elements = [Line2D([0], [0], marker=marker, color='w', markerfacecolor=colors[i], 
                                markersize=6, markeredgecolor='k', label=phenotype_labels[i]) 
                        for i in range(len(colors))]

        title = (f"Simulated tissue : $p_{{EM}}$={parameters['p2']}, $p_{{ME}}$={parameters['p1']}"
                 )

        plt.title(title, fontsize=25)
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.legend(handles=legend_elements, title='Phenotypes', loc='upper left', fontsize=16, markerscale=2)
        plt.show()

    return state_array

def sample(width=500, height=500, slide_dim=60, seed=None, p1=None, p2=None, s=None):
    """
    Simulate the growth of a tumor on a circular area, 
    then randomly sample a region simulating a visium slide.
    """

    import numpy as np
    import random
    import pandas as pd

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    # Full growth dimensions, center (cx, cy) 
    # and radius of the circular region where tumor expands
    
    cx, cy = width // 2, height // 2
    slide = np.zeros((height, width), dtype=int)

    radius = width // 2 - slide_dim // 2  # Radius of the circular region

    slide[cx, cy] = random.choice([-1, 1])  # Randomly set the initial agent to 1 or -1

    # Create the circular barrier
    jj, ii = np.meshgrid(np.arange(width), np.arange(height))
    sq_dist = (ii - cy)**2 + (jj - cx)**2
    slide[sq_dist > radius**2] = 2

    counts = dict(zip(*np.unique(slide, return_counts=True)))
    steps = counts.get(0, 0)

    if p1 is None:

        p1 = np.random.exponential(scale=0.05)

        # Ensure parameters are within valid and not too extreme ranges
        p1 = max(p1, 0.01)

    if p2 is None:

        p2 = np.random.exponential(scale=0.05)

        # Ensure parameters are within valid and not too extreme ranges
        p2 = max(p2, 0.01)

    if s is None:

        s = np.random.laplace(loc=0, scale=0.2)

        # Ensure parameters are within valid and not too extreme ranges
        s = np.clip(s, -1, 1)

    # Starting side for tumor expansion
    starting_side = random.choice(['left', 'right', 'top', 'bottom'])

    params = {
        'p1': np.round(p1, 2),
        'p2': np.round(p2, 2),
        's': np.round(s, 2),
        'grid_type': 'hex',
        'starting_side': starting_side,
    }

    model = SwitchingGrowthModel(width=width, height=height, p1=p1, p2=p2, s=s, state_array_config=slide, grid_type=params['grid_type'], seed=seed)
  
    for step in range(steps):
        model.step()
        if not model.frontier_p1 and not model.frontier_n1:
            break

    state_array = model.get_state_array().T
    '''
    # Sampling
    rx, ry = cx, cy
    vx_tb = cx #- int(slide_dim/2) + ry
    vy_lr = cy #- int(slide_dim/2) + ry
    sampling_vertex = {'top': (rx, ry),
                        'bottom': (rx, ry),
                        'left': (rx, ry),
                        'right': (rx, ry)} 
    '''
    rx, ry = random.randint(0, 5), random.randint(-5, 5)
    vx_tb = cx - int(slide_dim/2) + ry
    vy_lr = cy - int(slide_dim/2) + ry
    sampling_vertex = {'top': (vx_tb, rx),
                        'bottom': (vx_tb, height - slide_dim + ry),
                        'left': (rx, vy_lr),
                        'right': (width - slide_dim + ry, vy_lr)} 
    
    vx, vy = sampling_vertex[starting_side]

    sample = state_array[vy : vy + slide_dim, vx : vx + slide_dim]

    indices = np.indices(sample.shape)

    i = indices[0].ravel()  # Coordinate x (indici di riga)
    j = indices[1].ravel()  # Coordinate y (indici di colonna)
    phenotype = sample.ravel() # Valori
    type = phenotype.copy()
    type[(type == -1) | (type == 1)] = 0  # Convert MASKED to EMPTY

    # 4. Creiamo il DataFrame Pandas
    df = pd.DataFrame({
        'x': i,
        'y': j,
        'phenotype': phenotype,
        'type': type,
    })

    MI = calculate_moran_matrix(sample)
    components, NClades, _ = clades_statistics(sample)
    PhCounts = calculate_phenotype_counts(sample)
    MI2 = calculate_moran_matrix(sample, order=2)

    real_statistics = _format_results(MI, MI2, components, PhCounts, NClades)

    return params, df, sample, real_statistics

