from env.scheduling_env import SchedulingEnv
import pandas as pd
import numpy as np
import random

def load_tasks():
    return pd.read_csv("data/task_samples.csv").to_dict("records")

def evaluate_dqn(agent, episodes=50):
    env = SchedulingEnv()
    rewards = []

    for _ in range(episodes):
        state = env.reset()
        tasks = load_tasks()
        random.shuffle(tasks)
        for t in tasks:
            env.add_task(t)

        total = 0
        while env.queue:
            action = agent.select_action(state)
            state, reward, _ = env.step(action)
            total += reward

        rewards.append(total)

    return {"avg_reward": float(np.mean(rewards))}

def evaluate_fifo():
    tasks = load_tasks()
    time = 0
    completed = 0

    for t in tasks:
        time += t["execution_time"]
        if time <= t["deadline"]:
            completed += 1

    return {"tasks_completed": completed, "total_tasks": len(tasks)}
