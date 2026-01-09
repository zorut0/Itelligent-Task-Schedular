import random
from collections import deque

class ReplayBuffer:
    def __init__(self, capacity=50000):
        self.buffer = deque(maxlen=capacity)

    def push(self,s,a,r,ns,d):
        self.buffer.append((s,a,r,ns,d))

    def sample(self,batch):
        return random.sample(self.buffer,batch)

    def __len__(self):
        return len(self.buffer)
