# Reproducibility audit — unresolved details in the source paper

This document separates what is explicitly stated in arXiv:2406.01548v3 from what cannot be uniquely inferred from its 14 pages.

## Explicitly reported settings

### Mountain Car (Section VIII-A)

- State: position `xi_1` in `[-1.2, 0.6]`, velocity `xi_2` in `[-0.07, 0.07]`.
- Input: continuous acceleration `v` in `[-1,1]`.
- Dynamics: `xi[k+1] = A xi[k] + Phi(xi[k]) + B v[k]`, with `A=[[1,1],[0,1]]`, `B=[[0],[0.001]]`, `Phi=[0,-0.0025 cos(3 xi_1)]^T`.
- Local Lipschitz over-approximations: `Lf_xi=1.0025`, `Lf_v=0.001`.
- Goal position: `xi_1*=0.6`; symbolic goal state has both reward envelopes zero; all other symbolic states have both reward envelopes `-1`.
- Experiment 1: `n_xi=160`, `alpha=0.4`, `gamma=0.99`, exploration probability `0.4`.
- Experiment 2: `n_xi in {40,80,160}`, `n_v in {3,6,12}`, `alpha=0.4`, `gamma=0.5`, exploration probability `0.4`.
- Table I precision entries (columns `n_xi=40,80,160`): `n_v=3: 2,1.11,1.27`; `n_v=6: 1.99,1.8295,1.1424`; `n_v=12: 1.98,1.18,0.8558`.
- Experiment 3: `n_xi={40,60,80,100,120,140,160}`, `n_v=3`; non-similarity ratio `rho = number of non-similar state-action pairs / n_xi^2`.

### Van der Pol (Section VIII-B)

- `x[k+1]=x[k]+tau*v[k]`.
- `v[k+1]=v[k]+tau*(zeta*(1-x[k]^2)*v[k]-x[k]+u[k])`.
- `tau=0.01`, `zeta=2`, `x in [-2,2]`, `v in [-3,3]`, `u in {-1,0,1}`.
- Goal is origin; reward `g(x,v)=-(x^2+v^2)`.
- Reported abstraction parameters `eta=1/20`, `mu=1/20`; `alpha=0.5`, `gamma=0.9`.
- Figure 9 qualitatively reports uniform-grid Q-learning oscillating/failing to reach the target while symbolic-abstraction Q-learning enters the red goal region.

## Details not specified sufficiently for exact figure/table regeneration

1. Numeric initial states and reset distributions for both case studies are not specified in the article text.
2. Random seeds, exact episode counts, and the precise exploration schedule are not fully stated.
3. The precise indexing convention for `n_xi` (number of intervals per coordinate versus total state cells) is not spelled out consistently in the prose/figures.
4. The Mountain Car continuous action quantizer's representative-action convention and the exact interpretation of `n_v` require confirmation from the authors or supplementary code.
5. The paper states the Van der Pol action set is discrete, yet reports `mu=1/20`; the mapping of that quantizer parameter to the three-element action set is not fully explained.
6. Exact reward extrema and boundary/terminal handling are not specified at implementation level.
7. The article gives plotted trajectories and policies, but not the underlying numerical arrays.
8. The theorem statements depend on stated compactness/Lipschitz/initialization assumptions. A numerical implementation alone does not establish these proofs.

## Integrity rule

Do not label generated curves as the paper's original results. Label them as *independent reproduction runs* and record seeds, initial states, package versions, grid conventions, episode counts, and deviations. Only after the numerical values and figures match the article within declared tolerances should a result be called reproduced.
