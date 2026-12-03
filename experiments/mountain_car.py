"""Author: Amine Khourdouch. Independent research implementation.
Mountain Car experiment configurations reported in Section VIII-A.
"""
from symbolic_q_learning import grid_cells, action_cells, build_symbolic_model, SymbolicQLearner
from symbolic_q_learning.cases import *

# The paper reports n_xi=160 states per state coordinate and n_v=3,6,12
# symbolic action intervals for its parameter studies. The first experiment
# uses alpha=.4, gamma=.99, exploration=.4. Experiment 2 uses gamma=.5.

def run(start_state, n_xi=160,n_v=3,episodes=500,max_steps=600,alpha=.4,gamma=.99,seed=0):
    states=grid_cells(MC_BOUNDS,(n_xi,n_xi))
    actions=action_cells(MC_ACTION_BOUNDS,(n_v,))
    # Paper assigns g=g=0 to the symbolic goal state s* containing xi1*=0.6,
    # and -1 to every other symbolic state. Apply this after abstraction.
    def reward_at_cell(center, action):
        goal_cell = center[0] >= MC_BOUNDS[0][1] - (MC_BOUNDS[0][1]-MC_BOUNDS[0][0])/n_xi
        return 0.0 if goal_cell else -1.0
    model=build_symbolic_model(states,actions,mountain_car_dynamics,
        MC_LF_STATE,MC_LF_ACTION,reward_at_cell,0.0,0.0)
    learner=SymbolicQLearner(model,alpha,gamma,epsilon=.4,seed=seed)
    # Starting state is supplied by the user/run config; paper does not state
    # a numeric initial condition in the textual description.
    history=learner.train(episodes,max_steps,start_state=start_state)
    return model,learner,history

if __name__=='__main__':
    raise SystemExit("Supply a documented start_state index to run(); the article does not specify a numeric initial condition in its text.")
    model,learner,history=run(start_state=0)
    print(f"states={len(model.states)} actions={len(model.actions)} episodes={len(history)}")
