"""Author: Amine Khourdouch. Independent research implementation.
Transition-system abstraction used in the paper (equations 7--9).
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
from typing import Callable, Sequence
import numpy as np

@dataclass(frozen=True)
class Cell:
    index: int
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    @property
    def center(self) -> np.ndarray:
        return (np.asarray(self.lower) + np.asarray(self.upper)) / 2

@dataclass(frozen=True)
class SymbolicAction:
    index: int
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    @property
    def center(self) -> np.ndarray:
        return (np.asarray(self.lower) + np.asarray(self.upper)) / 2

@dataclass
class SymbolicModel:
    states: list[Cell]
    actions: list[SymbolicAction]
    successors: list[list[list[int]]]
    reward_min: np.ndarray
    reward_max: np.ndarray


def grid_cells(bounds: Sequence[tuple[float,float]], counts: Sequence[int]) -> list[Cell]:
    """Cartesian interval partition; boundaries are closed up to measure-zero overlaps."""
    axes = [np.linspace(lo, hi, n + 1) for (lo,hi),n in zip(bounds,counts)]
    cells=[]
    for idx, multi in enumerate(product(*[range(n) for n in counts])):
        lo=tuple(float(axes[d][i]) for d,i in enumerate(multi))
        hi=tuple(float(axes[d][i+1]) for d,i in enumerate(multi))
        cells.append(Cell(idx,lo,hi))
    return cells


def action_cells(bounds: Sequence[tuple[float,float]], counts: Sequence[int],
                 discrete: Sequence[Sequence[float]] | None = None) -> list[SymbolicAction]:
    if discrete is not None:
        return [SymbolicAction(i,tuple([float(x) for x in a]),tuple([float(x) for x in a])) for i,a in enumerate(discrete)]
    axes=[np.linspace(lo,hi,n+1) for (lo,hi),n in zip(bounds,counts)]
    out=[]
    for idx,multi in enumerate(product(*[range(n) for n in counts])):
        out.append(SymbolicAction(idx,tuple(float(axes[d][i]) for d,i in enumerate(multi)),
                                  tuple(float(axes[d][i+1]) for d,i in enumerate(multi))))
    return out


def build_symbolic_model(states: list[Cell], actions: list[SymbolicAction],
                         dynamics: Callable[[np.ndarray,np.ndarray],np.ndarray],
                         lf_state: float, lf_action: float,
                         reward: Callable[[np.ndarray,np.ndarray],float],
                         reward_lipschitz_state: float, reward_lipschitz_action: float) -> SymbolicModel:
    """Implements equations (8)-(9): center image plus Lipschitz infinity-ball.

    The radius is L_f^xi*eta + L_f^v*mu, where eta and mu are the
    maximum infinity-norm cell widths of the state and action cells.
    A successor is included iff its box intersects the reachable box.
    Reward extrema use the corresponding Lipschitz enclosure around the
    cell/action center; this is conservative and explicit.
    """
    n,m=len(states),len(actions)
    succ=[[[] for _ in range(m)] for _ in range(n)]
    rmin=np.zeros((n,m)); rmax=np.zeros((n,m))
    for si,s in enumerate(states):
        sc=s.center; eta=max((u-l) for l,u in zip(s.lower,s.upper))
        for ai,a in enumerate(actions):
            ac=a.center; mu=max((u-l) for l,u in zip(a.lower,a.upper))
            radius=lf_state*eta+lf_action*mu
            fc=np.asarray(dynamics(sc,ac),dtype=float)
            reach_lo=fc-radius; reach_hi=fc+radius
            for sp in states:
                if np.all(np.asarray(sp.upper)>=reach_lo) and np.all(np.asarray(sp.lower)<=reach_hi):
                    succ[si][ai].append(sp.index)
            if not succ[si][ai]:
                raise RuntimeError(f"Empty successor set for state={si}, action={ai}; check bounds/Lipschitz constants.")
            rc=float(reward(sc,ac))
            rg=reward_lipschitz_state*eta+reward_lipschitz_action*mu
            rmin[si,ai]=rc-rg; rmax[si,ai]=rc+rg
    return SymbolicModel(states,actions,succ,rmin,rmax)
