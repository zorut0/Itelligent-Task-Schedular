import numpy as np

class SchedulingEnv:
    def __init__(self):
        self.time = 0
        self.queue = []

    def reset(self):
        self.time = 0
        self.queue = []
        return self.get_state()

    def add_task(self, task):
        self.queue.append(task)

    def get_state(self):
        if not self.queue:
            return np.zeros(4, dtype=np.float32)

        avg_wait = np.mean([self.time - t["arrival_time"] for t in self.queue])
        nearest_deadline = min(t["deadline"] for t in self.queue)

        return np.array([
            len(self.queue)/10,
            avg_wait/10,
            self.time/50,
            (nearest_deadline - self.time)/10
        ], dtype=np.float32)

    def step(self, action):
        if not self.queue:
            return self.get_state(), 0, True

        if action == 0:
            task = self.queue.pop(0)
        elif action == 1:
            task = min(self.queue, key=lambda x: x["execution_time"])
            self.queue.remove(task)
        elif action == 2:
            task = min(self.queue, key=lambda x: x["deadline"])
            self.queue.remove(task)
        else:
            task = max(self.queue, key=lambda x: x.get("priority",1))
            self.queue.remove(task)

        self.time += task["execution_time"]
        wait = self.time - task["arrival_time"]
        slack = task["deadline"] - self.time

        reward = (5 + min(slack*0.5,10)) if slack>=0 else (-5 + max(slack*0.5,-10))
        reward -= 0.02 * wait

        return self.get_state(), reward, False
