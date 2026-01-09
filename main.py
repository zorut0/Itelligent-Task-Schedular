from training.train_dqn import train_dqn
from evaluation.evaluate import evaluate_dqn, evaluate_fifo

print("Starting Training")
agent=train_dqn(500)

print("DQN Evaluation:",evaluate_dqn(agent))
print("FIFO Evaluation:",evaluate_fifo())
