# Neural Navigator: Learn Reinforcement Learning

Welcome to **Neural Navigator**. This project teaches you how to train an AI "Agent" to explore a world, find treasure, and avoid death—all by itself.

You will learn **Deep Q-Learning (DQN)**, the algorithm DeepMind used to master Atari games.

## The Mission
You are the architect of a tiny brain. The agent starts knowing nothing. It wanders randomly.
-   When it hits a **Wall** or **Pit**, it gets a negative reward (Pain).
-   When it finds the **Goal**, it gets a positive reward (Pleasure).
-   Over thousands of steps, the neural network learns to map "What I see" (State) to "What I should do" (Action).

## Project Structure

1.  `env.py`: The **World**. A custom Grid Environment. No complex Gym dependencies—just pure Python logic.
2.  `brain.py`: The **Agent**. A PyTorch Neural Network that estimates the "Value" of actions.
3.  `train.py`: The **Loop**. Where the Agent interacts with the World and learns from its mistakes.

## Key Concepts You Will Learn

### 1. The Bellman Equation (Q-Learning)
How do you know an action is good *now* if the reward comes *later*?
We estimate the **Future Reward**:
`Q(state, action) = Reward + Gamma * max(Q(next_state, all_actions))`
(Gamma is the "discount factor"—how much we care about the future vs. now.)

### 2. Experience Replay
Neural Networks forget easily. If we only train on what just happened, the agent overfits to the current room.
Instead, we save every move to a **Replay Memory** buffer and train on random batches from the past. This stabilizes learning.

### 3. Exploration vs. Exploitation (Epsilon-Greedy)
-   **Explore**: Try random moves to find new paths (High Epsilon).
-   **Exploit**: Use what we know to get the best score (Low Epsilon).
We start with 100% Exploration and decay to 1% over time.

## How to Run

1.  **Install**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Train**:
    ```bash
    python train.py
    ```
    Watch the "Win Rate" go up in real-time!

3.  **Visualize**:
    The script will print the grid to your console so you can watch the agent learn.
    -   `A` = Agent
    -   `G` = Goal (Treasure)
    -   `X` = Trap/Pit
    -   `#` = Wall
