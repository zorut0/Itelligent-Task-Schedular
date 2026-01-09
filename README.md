🧠 Intelligent Task Scheduling System using Deep Reinforcement Learning

An interactive AI-based task scheduling system that uses Deep Q-Networks (DQN) to intelligently schedule tasks and compares its performance with a traditional FIFO scheduler, visualized through a modern web dashboard.

🚀 Project Overview

Task scheduling is a critical problem in operating systems, cloud computing, and distributed systems.
Traditional schedulers like FIFO are static and cannot adapt to dynamic workloads.

This project implements an Intelligent Task Scheduler using Reinforcement Learning, where an agent learns optimal scheduling strategies by interacting with task data and maximizing long-term rewards.

A real-time web dashboard is provided to visualize:

Current executing task

Scheduling strategy chosen by DQN

Reward progression

FIFO vs DQN comparison

Live task queue and charts

🎯 Key Features

✅ Deep Q-Network (DQN) based scheduler

✅ CSV-based real task workload input

✅ FIFO baseline scheduler for comparison

✅ Real-time task execution visualization

✅ Live reward graph (Chart.js)

✅ Auto-run scheduling mode

✅ Interactive web dashboard (FastAPI + HTML/CSS/JS)

✅ Clean, responsive UI with animations

🏗️ System Architecture

Task CSV Data

      ↓

Scheduling Environment

      ↓

DQN Agent (Neural Network)

      ↓

Action Selection (FIFO / SJF / EDF / PRIORITY)

      ↓

Reward Calculation

      ↓

Web Dashboard Visualization

🧩 Modules Description

1️⃣ Reinforcement Learning Engine

Custom scheduling environment

State representation of task queue

Action space: FIFO, SJF, EDF, Priority

Reward based on waiting time & deadline misses

2️⃣ DQN Agent

Neural network based decision maker

Experience replay buffer

Target network updates

ε-greedy exploration

3️⃣ Evaluation Module

Evaluates DQN performance

Compares against FIFO scheduler

Computes average rewards & task completion

4️⃣ Web Dashboard

FastAPI backend

HTML + CSS + JavaScript frontend

Live charts and task tables

Auto-run simulation mode

📂 Project Folder Structure

Intelligent-Task_Scheduling-RL/

│

├── agent/

│   └── dqn_agent.py

│

├── env/

│   └── scheduling_env.py

│

├── training/

│   └── train_dqn.py

│

├── evaluation/

│   └── evaluate.py

│

├── data/

│   └── task_samples.csv

│

├── web/

│   ├── web_api.py

│   ├── dashboard.html

│   └── static/

│       └── style.css

│

├── main.py

├── requirements.txt

└── README.md

🛠️ Technologies Used

Programming Language: Python

Reinforcement Learning: Deep Q-Network (DQN)

Backend: FastAPI

Frontend: HTML, CSS, JavaScript

Visualization: Chart.js

Data Handling: Pandas, NumPy

ML Framework: PyTorch

▶️ How to Run the Project

1️⃣ Clone the repository

git clone https://github.com/your-username/Intelligent-Task_Scheduling-RL.git
cd Intelligent-Task_Scheduling-RL

2️⃣ Install dependencies

pip install -r requirements.txt

3️⃣ Train & evaluate the model

python main.py

4️⃣ Start the web dashboard

uvicorn web.web_api:app --reload

5️⃣ Open in browser

http://127.0.0.1:8000/

📊 Dashboard Capabilities

View current task execution

See DQN-selected scheduling strategy

Compare FIFO vs DQN performance

Observe reward trends in real time

Monitor task queue dynamically

Run simulation step-by-step or automatically

📈 Sample Output Metrics

Average Reward

Tasks Completed within Deadline

Remaining Task Count

Reward vs Time Graph

🔮 Future Enhancements

Multi-core and distributed scheduling

Energy-aware reward optimization

Advanced RL algorithms (Double DQN, PPO, A3C)

Cloud workload trace integration

Exportable performance reports

Dark/Light theme toggle

🎓 Academic Relevance

This project demonstrates:

Practical application of Reinforcement Learning

Intelligent decision-making systems

Comparison between AI and traditional algorithms

Full-stack AI system design

Ideal for:

Final year projects

Research demonstrations

AI & OS coursework

📜 License

This project is for educational and academic use.

👨‍💻 Author

Shaik Mahummad

Project – Reinforcement Learning
