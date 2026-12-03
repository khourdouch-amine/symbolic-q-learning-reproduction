"""Author: Amine Khourdouch. Independent research implementation.
Center-representative uniform Q-learning baseline (Algorithm 2).
"""
from __future__ import annotations
import numpy as np
from .model import grid_cells, action_cells

class UniformQLearner:
    def __init__(self, state_cells, action_cells_, dynamics, reward, alpha=.5, gamma=.9, epsilon=.4, seed=0):
        self.states=state_cells; self.actions=action_cells_; self.dynamics=dynamics; self.reward=reward
        self.alpha=alpha; self.gamma=gamma; self.epsilon=epsilon; self.rng=np.random.default_rng(seed)
        self.q=np.zeros((len(state_cells),len(action_cells_)))
        self.state_centers=np.asarray([s.center for s in state_cells])

    def nearest_state(self,x):
        # Algorithm 2 associates the observed successor with its closest representative point.
        return int(np.argmin(np.max(np.abs(self.state_centers-np.asarray(x)),axis=1)))

    def train(self,episodes,max_steps,start_state):
        history=[]
        for ep in range(episodes):
            s=int(start_state); ret=0.0
            for t in range(max_steps):
                a=int(self.rng.integers(len(self.actions))) if self.rng.random()<self.epsilon else int(np.argmax(self.q[s]))
                x_next=self.dynamics(self.states[s].center,self.actions[a].center)
                sp=self.nearest_state(x_next); r=float(self.reward(self.states[s].center,self.actions[a].center))
                self.q[s,a]+=self.alpha*(r+self.gamma*np.max(self.q[sp])-self.q[s,a])
                s=sp; ret+=r
            history.append({"episode":ep,"steps":t+1,"return":ret})
        return history
