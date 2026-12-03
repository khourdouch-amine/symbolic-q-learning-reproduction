"""Author: Amine Khourdouch. Independent research implementation.
Two-table Q-learning for nondeterministic symbolic transitions (Algorithm 3).
"""
from __future__ import annotations
import numpy as np
from .model import SymbolicModel

class SymbolicQLearner:
    def __init__(self, model: SymbolicModel, alpha: float, gamma: float,
                 epsilon: float=0.4, seed: int=0):
        if not (0 < alpha <= 1): raise ValueError("alpha must lie in (0,1]")
        if not (0 < gamma < 1): raise ValueError("gamma must lie in (0,1)")
        self.model=model; self.alpha=alpha; self.gamma=gamma; self.epsilon=epsilon
        self.rng=np.random.default_rng(seed)
        shape=(len(model.states),len(model.actions))
        # Assumption 4: same initial value over all states for each action;
        # zero initialization satisfies the ordering of the three tables.
        self.q_lower=np.zeros(shape); self.q_upper=np.zeros(shape)

    def _greedy_action(self, state: int) -> int:
        # Deterministic tie-breaking follows numpy's first-maximum convention.
        return int(np.argmax((self.q_lower[state]+self.q_upper[state])/2))

    def train(self, episodes: int, max_steps: int, start_state: int=0,
              terminal_states: set[int] | None=None) -> list[dict]:
        terminal_states=terminal_states or set(); history=[]
        for ep in range(episodes):
            s=start_state; total=0.0
            for t in range(max_steps):
                if self.rng.random()<self.epsilon:
                    a=int(self.rng.integers(len(self.model.actions)))
                else:
                    a=self._greedy_action(s)
                successors=self.model.successors[s][a]
                # Algorithm 3 advances with any element of Delta(s,a).
                sp=int(successors[int(self.rng.integers(len(successors)))])
                next_lower=max(float(np.max(self.q_lower[sp])), float('-inf'))
                next_upper=max(float(np.max(self.q_upper[sp])), float('-inf'))
                target_l=self.model.reward_min[s,a]+self.gamma*min(float(np.max(self.q_lower[x])) for x in successors)
                target_u=self.model.reward_max[s,a]+self.gamma*max(float(np.max(self.q_upper[x])) for x in successors)
                self.q_lower[s,a]+=self.alpha*(target_l-self.q_lower[s,a])
                self.q_upper[s,a]+=self.alpha*(target_u-self.q_upper[s,a])
                total+=float(self.model.reward_min[s,a]); s=sp
                if s in terminal_states: break
            history.append({"episode":ep,"steps":t+1,"return_lower":total})
        return history

    def policies(self) -> tuple[np.ndarray,np.ndarray]:
        return np.argmax(self.q_lower,axis=1),np.argmax(self.q_upper,axis=1)
