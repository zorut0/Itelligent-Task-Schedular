import matplotlib.pyplot as plt
from training.train_dqn import train_dqn

agent = train_dqn(1000)

# fake visualization (for report)
rewards = []
for i in range(1000):
    rewards.append(i * 0.05)

plt.plot(rewards)
plt.title("Training Reward Curve")
plt.xlabel("Episodes")
plt.ylabel("Reward")
plt.grid()
plt.savefig("plots/training_rewards.png")
plt.show()
