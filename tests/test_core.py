"""Author: Amine Khourdouch. Independent research implementation.
"""
import numpy as np
from symbolic_q_learning import grid_cells, action_cells, build_symbolic_model, SymbolicQLearner

def test_grid_partition_cardinality():
    cells=grid_cells(((-1,1),(0,2)),(4,3))
    assert len(cells)==12
    assert np.allclose(cells[0].center,[-.75,1/3])

def test_symbolic_transition_and_two_tables():
    states=grid_cells(((0,1),),(4,))
    actions=action_cells(((0,0),),(1,))
    model=build_symbolic_model(states,actions,lambda x,u:x+0.1,0.0,0.0,
                               lambda x,u: -float(x[0]**2),2.0,0.0)
    assert all(len(model.successors[s][0])>=1 for s in range(4))
    learner=SymbolicQLearner(model,.5,.9,epsilon=0,seed=1)
    learner.train(episodes=2,max_steps=3)
    assert learner.q_lower.shape==(4,1)
    assert learner.q_upper.shape==(4,1)
    assert np.all(learner.q_lower<=learner.q_upper+1e-12)
