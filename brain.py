import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from collections import deque

class DQN(nn.Module):
    """
    Deep Q-Network: The Brain.
    Maps State -> Q-Values for each action.
    """
    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )

    def forward(self, x):
        return self.net(x)

class Agent:
    """
    The Learner. Handles the memory and training loop.
    """
    def __init__(self, state_dim, action_dim):
        self.action_dim = action_dim
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Networks
        self.policy_net = DQN(state_dim, action_dim).to(self.device)
        self.target_net = DQN(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict()) # Sync initially

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=1e-3)
        self.memory = deque(maxlen=10000) # Replay Buffer

        # Hyperparameters
        self.batch_size = 64
        self.gamma = 0.99 # Discount factor
        self.epsilon = 1.0 # Exploration rate (starts high)
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995

    def act(self, state):
        """Epsilon-Greedy Action Selection"""
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim-1) # Explore

        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.policy_net(state_t)
        return torch.argmax(q_values).item() # Exploit

    def remember(self, state, action, reward, next_state, done):
        """Store experience in replay buffer"""
        self.memory.append((state, action, reward, next_state, done))

    def replay(self):
        """Train on a batch of past experiences"""
        if len(self.memory) < self.batch_size:
            return 0.0 # Not enough memory yet

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        # Convert to tensors
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        # --- The Q-Learning Update ---

        # 1. Get current Q-values for the actions we took
        current_q = self.policy_net(states).gather(1, actions)

        # 2. Get max Q-values for next states (from Target Net)
        next_q = self.target_net(next_states).max(1)[0].unsqueeze(1)

        # 3. Calculate Target Q = Reward + Gamma * Next_Q
        target_q = rewards + (self.gamma * next_q * (1 - dones))

        # 4. Compute Loss (MSE)
        loss = nn.MSELoss()(current_q, target_q)

        # 5. Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        return loss.item()

    def update_target_network(self):
        """Copy weights from Policy Net to Target Net (stabilizes training)"""
        self.target_net.load_state_dict(self.policy_net.state_dict())
