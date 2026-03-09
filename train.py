import time
from env import GridWorld
from brain import Agent
import sys

def train():
    # Initialize World and Agent
    env = GridWorld(size=5)
    agent = Agent(state_dim=env.state_dim, action_dim=env.n_actions)

    episodes = 500
    print(f"Starting Training for {episodes} episodes...")
    print("------------------------------------------")

    wins = 0

    for e in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False

        while not done:
            # 1. Choose Action
            action = agent.act(state)

            # 2. Step in Environment
            next_state, reward, done = env.step(action)

            # 3. Store in Memory
            agent.remember(state, action, reward, next_state, done)

            # 4. Train Brain
            loss = agent.replay()

            state = next_state
            total_reward += reward

            # Visualize the last few episodes
            if e > episodes - 5:
                # Clear screen command (works on most Unix terminals)
                print("\033[H\033[J")
                print(f"Episode {e+1} (Watching the Agent Play)")
                env.render()
                time.sleep(0.1)

        # Update Target Network every 10 episodes
        if e % 10 == 0:
            agent.update_target_network()

        if reward > 0: # If we ended with positive reward, we likely won
            wins += 1

        # Logging
        if (e+1) % 10 == 0:
            win_rate = wins / 10.0
            print(f"Episode {e+1}/{episodes} | Epsilon: {agent.epsilon:.2f} | Win Rate (last 10): {win_rate*100:.0f}% | Reward: {total_reward:.1f}")
            wins = 0

    print("------------------------------------------")
    print("Training Complete!")

    # Save the brain
    # torch.save(agent.policy_net.state_dict(), "navigator_brain.pth")

if __name__ == "__main__":
    train()
