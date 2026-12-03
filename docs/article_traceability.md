# Article-to-code traceability

| Article location | Scientific object | Implementation |
|---|---|---|
| Section III, (1)–(4) | Discrete-time plant, Lipschitz dynamics, classical Q-learning | `cases.py`; model callbacks |
| Section III, Assumptions 1–3 | Dynamics/action/reward regularity and compactness | Constants and assumptions documented per case; no automatic theorem certification |
| Section III-C, Algorithm 2 | Uniform discretization baseline and representative-point mismatch | Described in README/audit; a separately validated baseline remains to be added |
| Section IV, Definition 1, (5)–(9) | Transition system, quantizer, nondeterministic successor relation, reward extrema | `model.py` |
| Section IV, Proposition 1 | Alternating simulation relation | Structural inclusion is represented by cell membership; a machine-checkable proof certificate is not yet implemented |
| Section V, (11)–(20), Theorem 2 | Extremal returns, Bellman equations, optimal policies | `learning.py` |
| Section VI, Assumption 4, Theorem 3 | Initialization and continuous Q-value enclosure | Both tables initialized identically at zero; invariant tested numerically, not a proof of theorem hypotheses |
| Section VI, Theorems 4–6, Corollary 3 | Lipschitz gap recursion, epsilon precision, stability/LMI condition | Analytical formulas documented; numerical LMI/SDP solver is not implemented |
| Section VII | Lower/upper controller refinement | `SymbolicQLearner.policies()` |
| Section VIII-A | Mountain Car | `cases.py`, `experiments/mountain_car.py` |
| Section VIII-B | Controlled Van der Pol oscillator | `cases.py`, `experiments/van_der_pol.py` |

## Equation-level conventions

- Plant: `xi[k+1] = f(xi[k],v[k])`.
- Reachability enclosure: center image `f(sc,ac)` expanded by `Lf_xi*eta + Lf_v*mu` in the infinity norm.
- A target cell is a successor iff it intersects that enclosure.
- Reward envelope: `g_min(s,a) = min_{xi in s,v in a} g(xi,v)` and `g_max(s,a) = max_{xi in s,v in a} g(xi,v)`.
- Lower Q backup: `g_min + gamma * min_{s' in Delta(s,a)} max_{a' in A_D(s')} Q_lower(s',a')`.
- Upper Q backup: `g_max + gamma * max_{s' in Delta(s,a)} max_{a' in A_D(s')} Q_upper(s',a')`.
- Refined controllers: for the symbolic cell containing the observed continuous state, choose an action maximizing the corresponding lower or upper table.
