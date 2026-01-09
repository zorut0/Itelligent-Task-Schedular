import torch, random, numpy as np
import torch.nn as nn, torch.optim as optim
from utils.replay_buffer import ReplayBuffer

class Net(nn.Module):
    def __init__(self,s,a):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(s,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,a))
    def forward(self,x): return self.net(x)

class DQNAgent:
    def __init__(self,s,a):
        self.gamma=0.99
        self.epsilon=1.0
        self.epsilon_min=0.1
        self.epsilon_decay=0.999
        self.batch=64
        self.policy=Net(s,a)
        self.target=Net(s,a)
        self.target.load_state_dict(self.policy.state_dict())
        self.opt=optim.Adam(self.policy.parameters(),lr=0.001)
        self.memory=ReplayBuffer()

    def select_action(self,state):
        if random.random()<self.epsilon: return random.randint(0,3)
        return torch.argmax(self.policy(torch.FloatTensor(state))).item()

    def train_step(self):
        if len(self.memory)<self.batch: return
        s,a,r,ns,d=zip(*self.memory.sample(self.batch))
        s=torch.FloatTensor(np.array(s)); ns=torch.FloatTensor(np.array(ns))
        a=torch.LongTensor(a).unsqueeze(1); r=torch.FloatTensor(r); d=torch.FloatTensor(d)
        q=self.policy(s).gather(1,a).squeeze()
        qn=self.target(ns).max(1)[0]
        tgt=r+self.gamma*qn*(1-d)
        loss=nn.MSELoss()(q,tgt.detach())
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        if self.epsilon>self.epsilon_min: self.epsilon*=self.epsilon_decay

    def update_target(self):
        self.target.load_state_dict(self.policy.state_dict())
