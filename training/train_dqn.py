from env.scheduling_env import SchedulingEnv
from agent.dqn_agent import DQNAgent
import pandas as pd
import random

def load_tasks_from_csv(path="data/task_samples.csv"):
    df = pd.read_csv(path)
    return df.to_dict("records")

def train_dqn(episodes=500):
    env = SchedulingEnv()
    agent = DQNAgent(4,4)

    all_tasks = load_tasks_from_csv()

    for ep in range(episodes):
        state = env.reset()

        # shuffle csv tasks each episode
        random.shuffle(all_tasks)
        for t in all_tasks:
            env.add_task(t)

        total = 0
        while env.queue:
            action = agent.select_action(state)
            ns, r, d = env.step(action)
            agent.memory.push(state, action, r, ns, d)
            agent.train_step()
            state = ns
            total += r

        if ep % 20 == 0:
            agent.update_target()
        if ep % 50 == 0:
            print(f"Episode {ep}, Reward: {total:.2f}")

    return agent
