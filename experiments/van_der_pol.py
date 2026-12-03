"""Author: Amine Khourdouch. Independent research implementation.
Van der Pol experiment from Section VIII-B (paper settings).
"""
from symbolic_q_learning import grid_cells, action_cells, build_symbolic_model, SymbolicQLearner
from symbolic_q_learning.cases import *

def run(start_state, episodes=2000,max_steps=20000,n_grid=80,seed=0):
    states=grid_cells(VDP_BOUNDS,(n_grid,n_grid))
    actions=action_cells(((-1,1),),(3,),discrete=VDP_ACTIONS)
    # Paper states eta=mu=1/20; use the explicitly reported local constants
    # only after deriving/verifying them for this model. The broad global
    # infinity-norm constants below are conservative analytical bounds.
    lf_x=1.0+VDP_TAU*(VDP_ZETA*5.0+1.0)
    lf_u=VDP_TAU
    # Reward is -||x||_2^2; on the declared bounded domain its Lipschitz
    # constant in infinity norm is bounded by 2*max(|x_i|).
    model=build_symbolic_model(states,actions,van_der_pol_dynamics,
        lf_x,lf_u,van_der_pol_reward,12.0,0.0)
    learner=SymbolicQLearner(model,alpha=.5,gamma=.9,epsilon=.4,seed=seed)
    history=learner.train(episodes,max_steps,start_state=start_state)
    return model,learner,history

if __name__=='__main__':
    raise SystemExit("Supply a documented start_state index; the article does not state a numeric initial condition in its text.")
    model,learner,history=run(start_state=0)
    print(f"states={len(model.states)} actions={len(model.actions)} episodes={len(history)}")
