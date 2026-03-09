import numpy as np
import random

class GridWorld:
    """
    A simple grid environment for Reinforcement Learning.
    The agent must reach the Goal (G) while avoiding Traps (X).
    """
    def __init__(self, size=5):
        self.size = size
        self.reset()

        # Action Space: 0=Up, 1=Right, 2=Down, 3=Left
        self.action_space = [0, 1, 2, 3]
        self.n_actions = 4
        self.state_dim = size * size # We flatten the grid as input

    def reset(self):
        """Generates a new random grid layout."""
        self.grid = np.zeros((self.size, self.size), dtype=int)
        self.agent_pos = [0, 0]
        self.goal_pos = [self.size-1, self.size-1]

        # Add random traps (approx 15% of grid)
        n_traps = int((self.size * self.size) * 0.15)
        for _ in range(n_traps):
            while True:
                r, c = random.randint(0, self.size-1), random.randint(0, self.size-1)
                # Don't place trap on start or goal
                if (r, c) == (0, 0) or (r, c) == (self.size-1, self.size-1):
                    continue
                self.grid[r, c] = -1 # Trap
                break

        self.steps = 0
        return self._get_state()

    def _get_state(self):
        """Returns the flattened grid with agent position."""
        # Create a representation: 0=Empty, 1=Agent, 2=Goal, -1=Trap
        state = self.grid.copy()
        state[self.goal_pos[0], self.goal_pos[1]] = 2
        state[self.agent_pos[0], self.agent_pos[1]] = 1
        return state.flatten()

    def step(self, action):
        """
        Takes an action and returns: (next_state, reward, done).
        Actions: 0=Up, 1=Right, 2=Down, 3=Left
        """
        self.steps += 1
        r, c = self.agent_pos

        # Move logic
        if action == 0: r = max(0, r-1)
        elif action == 1: c = min(self.size-1, c+1)
        elif action == 2: r = min(self.size-1, r+1)
        elif action == 3: c = max(0, c-1)

        new_pos = [r, c]
        reward = -0.1 # Slight penalty for each step to encourage speed
        done = False

        # Check collisions
        if new_pos == self.goal_pos:
            reward = 10 # Big reward for winning
            done = True
        elif self.grid[r, c] == -1: # Hit a trap
            reward = -5 # Big penalty for dying
            done = True
        elif self.steps > 50: # Took too long
            done = True

        self.agent_pos = new_pos
        return self._get_state(), reward, done

    def render(self):
        """Prints the grid to console."""
        chars = {0: '.', 1: 'A', 2: 'G', -1: 'X'}
        print("-" * (self.size * 2 + 1))
        for r in range(self.size):
            line = "|"
            for c in range(self.size):
                if [r, c] == self.agent_pos:
                    char = 'A'
                elif [r, c] == self.goal_pos:
                    char = 'G'
                else:
                    char = chars[self.grid[r, c]]
                line += f"{char} "
            print(line + "|")
        print("-" * (self.size * 2 + 1))
