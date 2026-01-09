from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from training.train_dqn import train_dqn
from env.scheduling_env import SchedulingEnv
import pandas as pd
import random, copy

app = FastAPI()
app.mount("/static", StaticFiles(directory="web/static"), name="static")

agent = train_dqn(1000)
env = SchedulingEnv()

def load_tasks():
    return pd.read_csv("data/task_samples.csv").to_dict("records")

fifo_tasks = []
fifo_index = 0
fifo_time = 0
fifo_completed = 0

@app.get("/", response_class=HTMLResponse)
def home():
    return open("web/dashboard.html", encoding="utf-8").read()

@app.get("/start")
def start():
    global fifo_tasks, fifo_index, fifo_time, fifo_completed

    env.reset()
    tasks = load_tasks()
    random.shuffle(tasks)

    fifo_tasks = copy.deepcopy(tasks)
    fifo_index = 0
    fifo_time = 0
    fifo_completed = 0

    for t in tasks:
        env.add_task(t)

    return {"queue": len(env.queue), "fifo_queue": len(fifo_tasks)}


@app.get("/tasks")
def tasks():
    return list(env.queue)



@app.get("/step")
def step():
    global fifo_index, fifo_time, fifo_completed

    state = env.get_state()
    action = agent.select_action(state)
    task = env.queue[0]
    _, reward, _ = env.step(action)

    # FIFO simulation
    fifo_task = None
    if fifo_index < len(fifo_tasks):
        fifo_task = fifo_tasks[fifo_index]
        fifo_time += fifo_task["execution_time"]
        if fifo_time <= fifo_task["deadline"]:
            fifo_completed += 1
        fifo_index += 1

    return {
        "current_task": task["id"],
        "strategy": ["FIFO","SJF","EDF","PRIORITY"][action],
        "reward": round(reward,2),
        "remaining": len(env.queue),
        "fifo_completed": fifo_completed
    }
