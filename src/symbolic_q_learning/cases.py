"""Author: Amine Khourdouch. Independent research implementation.
The two case-study dynamics and parameters transcribed from Section VIII.
"""
import numpy as np

# Mountain Car, equations (41), with state=(position, velocity).
MC_BOUNDS=((-1.2,0.6),(-0.07,0.07))
MC_ACTION_BOUNDS=((-1.0,1.0),)
MC_LF_STATE=1.0025
MC_LF_ACTION=0.001

def mountain_car_dynamics(x: np.ndarray,u: np.ndarray) -> np.ndarray:
    return np.array([x[0]+x[1], x[1]-0.0025*np.cos(3*x[0])+0.001*u[0]])

def mountain_car_reward(x: np.ndarray,u: np.ndarray) -> float:
    # Paper: reward 0 in the goal-position symbolic state, -1 elsewhere.
    # The goal is the terminal symbolic cell containing position xi_1*=0.6.
    # For a uniform n_xi partition this callback is specialized by the runner;
    # the generic threshold below is intentionally not used for experiments.
    return -1.0

# Van der Pol variant, equations (42)-(43).
VDP_BOUNDS=((-2.0,2.0),(-3.0,3.0))
VDP_ACTIONS=((-1.0,),(0.0,),(1.0,))
VDP_TAU=0.01
VDP_ZETA=2.0

def van_der_pol_dynamics(x: np.ndarray,u: np.ndarray) -> np.ndarray:
    pos,vel=x
    return np.array([pos+VDP_TAU*vel,
                     vel+VDP_TAU*(VDP_ZETA*(1-pos**2)*vel-pos+u[0])])

def van_der_pol_reward(x: np.ndarray,u: np.ndarray) -> float:
    return -(x[0]**2+x[1]**2)
