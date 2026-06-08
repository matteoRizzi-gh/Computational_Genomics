# File: models.py

# source code for a Mesa model simulating cell growth


from mesa import Agent, Model # pyright: ignore[reportMissingImports]
from mesa.space import HexSingleGrid, SingleGrid # pyright: ignore[reportMissingImports]
import numpy as np # pyright: ignore[reportMissingImports]

import random

from utils import CellState

# ============================
#  AGENT CLASSES
# ============================

class BarrierAgent(Agent):
    def __init__(self, unique_id, model):
        self.unique_id = unique_id
        self.model = model
        self.pos = None
    def step(self): pass

class CellAgent(Agent):
    def __init__(self, unique_id, model, cell_type):
        self.unique_id = unique_id
        self.model = model
        self.pos = None
        self.cell_type = cell_type
    def step(self): pass

# ============================
# MODEL CLASS
# ============================

class SwitchingGrowthModel(Model):

    def __init__(self, width, height, p1=0.1, p2=0.1, s=0, dataframe_config=None, seed=None, state_array_config=None, grid_type='hex'):
        super().__init__()

        if s < -1:
            s = -1

        self.seed = seed
        
        if seed is None:
            self.random = random.Random(self._seed)
        else:
            self.random = random.Random(self.seed)

        self.grid_type = grid_type

        if grid_type == 'hex':
            self.grid = HexSingleGrid(width, height, torus=False)
        elif grid_type == 'moore':
            self.grid = SingleGrid(width, height, torus=False)
        else:
            raise ValueError(f"Invalid grid type: {grid_type}. Choose 'hex' or 'moore'.")

        self.p1 = p1 # Probability of type TYPE_A cell duplicating into type TYPE_B
        self.p2 = p2 # Probability of type TYPE_B cell duplicating into type TYPE_A
        self.s = s # Selection pressure
        

        # Calculate selection probabilities.
        # p1s = 1/(1+(1+s)) = 1/(2+s).
        # This gives a bias towards type TYPE_B for s > 0.
        # If s < 0, it biases towards type TYPE_A.
        self.p1s = 1 / (2 + self.s)
        self.p2s = 1 - self.p1s

        # Two separate frontiers for each cell type
        self.frontier_p1 = [] # For type TYPE_A cells
        self.frontier_n1 = [] # For type TYPE_B cells

        self.next_id = 0

        # Raise value if both configurations are provided
        if dataframe_config is not None and state_array_config is not None:
            raise ValueError("Provide either a dataframe_config or a state_array_config, not both.")

        if dataframe_config is not None:
            self.initialize_from_dataframe(dataframe_config)
        elif state_array_config is not None:
            self.initialize_from_array(state_array_config)
        else:
            raise ValueError("Provide either a dataframe_config or a state_array_config.")

    def _get_agent_neighbors(self, pos, include_center=False):
        """ Wrapper method to get neighbors based on grid type. """   
        if self.grid_type == 'hex':
            return self.grid.get_neighborhood(pos, include_center=include_center)
        else: 
            return self.grid.get_neighborhood(pos, moore=True, include_center=include_center)
        
    def _populate_grid_from_dict(self, config_dict):
        """
        Populates the grid and frontier collections from a dictionary configuration.

        This method places agents on the grid based on the provided configuration dictionary,
        and initializes the frontier collections for both agent types.

        Parameters
        ----------
        config_dict : dict
            A dictionary mapping (x, y) coordinates to cell type values.
            Possible values include:
            - CellState.TYPE_A.value: Creates a Type A cell agent
            - CellState.TYPE_B.value: Creates a Type B cell agent
            - CellState.BARRIER.value: Creates a barrier agent
            - None or CellState.EMPTY.value: Leaves the cell empty

        Returns
        -------
        None
            This method modifies the model's grid and frontier collections in-place.

        Notes
        -----
        - For cell agents (Type A and B), this method also updates the frontier collections
          (frontier_p1 for Type A, frontier_n1 for Type B) if the agent has at least one
          empty neighboring cell.
        - This is a core method used by all grid initialization methods.
        """
        initial_agents = []
        for x in range(self.grid.width):
            for y in range(self.grid.height):
                cell_type_value = config_dict.get((x, y))

                if cell_type_value in [CellState.TYPE_A.value, CellState.TYPE_B.value]:
                    agent = CellAgent(self.next_id, self, CellState(cell_type_value))
                    self.grid.place_agent(agent, (x, y))
                    initial_agents.append(agent) # Collect all initial agents
                    self.next_id += 1
                elif cell_type_value == CellState.BARRIER.value:
                    agent = BarrierAgent(self.next_id, self)
                    self.grid.place_agent(agent, (x, y))
                    self.next_id += 1
                # If cell_type_value is None or EMPTY.value, do nothing.

        for agent in initial_agents:
            # Add only if it has empty neighbors
            if any(self.grid.is_cell_empty(pos) for pos in self._get_agent_neighbors(agent.pos)):
                if agent.cell_type == CellState.TYPE_A:
                    self.frontier_p1.append(agent)
                else: # TYPE_B
                    self.frontier_n1.append(agent)
        
    def initialize_from_dataframe(self, df):
        initial_config_dict = df.set_index(['y', 'x'])['type'].to_dict()

        self._populate_grid_from_dict(initial_config_dict)
    
    def initialize_from_array(self, state_array):
        initial_config_dict = {
            (x, y): state_array[x, y]
            for x in range(self.grid.width)
            for y in range(self.grid.height)
            if state_array[x, y] != CellState.EMPTY.value
        }

        self._populate_grid_from_dict(initial_config_dict)


    def step(self):
        # Termination check for both frontiers
        if not self.frontier_p1 and not self.frontier_n1:
            return

        # --- Selection logic to choose the parent pool ---
        parent_pool = None
        # Determine preferred pool based on selection probability
        if self.random.random() < self.p1s:
            # Try to select from type TYPE_A pool
            if self.frontier_p1:
                parent_pool = self.frontier_p1
            elif self.frontier_n1: # Fallback to type TYPE_B pool if type TYPE_A is empty
                parent_pool = self.frontier_n1
        else:
            # Try to select from type TYPE_B pool
            if self.frontier_n1:
                parent_pool = self.frontier_n1
            elif self.frontier_p1: # Fallback to type TYPE_A pool if type TYPE_B is empty
                parent_pool = self.frontier_p1

        if not parent_pool: # Should not happen if first check passes, but good practice
             return
        
        # --- Parent selection from the chosen pool ---
        parent = None
        while parent_pool:
            candidate = self.random.choice(parent_pool)
            empty_neighbors = [
                pos for pos in self._get_agent_neighbors(candidate.pos, include_center=False)
                if self.grid.is_cell_empty(pos)
            ]
            if empty_neighbors:
                parent = candidate
                break
            else:
                # This candidate is blocked. Remove it from its pool and try again.
                parent_pool.remove(candidate)

        if parent is None:
            return
        
        new_pos = self.random.choice(empty_neighbors)

        # --- Duplication & Switching Logic ---
        parent_type = parent.cell_type
        daughter_type = parent_type

        if parent_type == CellState.TYPE_A and self.random.random() < self.p1:

            daughter_type = CellState.TYPE_B if self.random.random() < 0.5 else CellState.TYPE_A
            parent.cell_type = CellState.TYPE_B if daughter_type == CellState.TYPE_A else CellState.TYPE_A

        elif parent_type == CellState.TYPE_B and self.random.random() < self.p2:

            daughter_type = CellState.TYPE_A if self.random.random() < 0.5 else CellState.TYPE_B
            parent.cell_type = CellState.TYPE_A if daughter_type == CellState.TYPE_B else CellState.TYPE_B

        daughter = CellAgent(self.next_id, self, daughter_type)
        self.grid.place_agent(daughter, new_pos)
        self.next_id += 1

        # --- Frontier update logic ---
        positions_to_update = self._get_agent_neighbors(new_pos, include_center=True)

        for pos in positions_to_update:
            cell_contents = self.grid.get_cell_list_contents(pos)
            if not cell_contents:
                continue
            
            agent = cell_contents[0]
            if not isinstance(agent, CellAgent):
                continue

            has_empty_neighbors = any(self.grid.is_cell_empty(neighbor_pos) 
                                    for neighbor_pos in self._get_agent_neighbors(agent.pos, include_center=False))
            
            # Check current frontier status
            is_in_p1_frontier = agent in self.frontier_p1
            is_in_n1_frontier = agent in self.frontier_n1

            if has_empty_neighbors:
                # Agent should be in a frontier. Add it if it's not, or move it if its type changed.
                if agent.cell_type == CellState.TYPE_A:
                    if is_in_n1_frontier: self.frontier_n1.remove(agent)  # Moved from TYPE_B to TYPE_A
                    if not is_in_p1_frontier: self.frontier_p1.append(agent)
                else:  # cell_type == TYPE_B
                    if is_in_p1_frontier: self.frontier_p1.remove(agent)  # Moved from TYPE_A to TYPE_B
                    if not is_in_n1_frontier: self.frontier_n1.append(agent)
            else:
                # Agent is now blocked. Remove it from whichever frontier it might be in.
                if is_in_p1_frontier:
                    self.frontier_p1.remove(agent)
                if is_in_n1_frontier:
                    self.frontier_n1.remove(agent)  

    def get_state_array(self):
        
        arr = np.zeros((self.grid.width, self.grid.height))
        for x in range(self.grid.width):
            for y in range(self.grid.height):
                cell_content = self.grid.get_cell_list_contents((x, y))
                if cell_content:
                    agent = cell_content[0]
                    if isinstance(agent, CellAgent):
                        arr[x, y] = agent.cell_type.value
                    elif isinstance(agent, BarrierAgent):
                        arr[x, y] = CellState.BARRIER.value
        return arr.astype(int)
