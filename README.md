# Symbolic Q-learning — personal research implementation

**Implementation author:** Amine Khourdouch
**Source paper:** Sadek Belamfedel Alaoui and Adnane Saoud, *How to discretize continuous state-action spaces in Q-learning: A symbolic control approach*, arXiv:2406.01548v3, 5 June 2024.

## Project description

This repository contains an implementation developed by **Amine Khourdouch** based on the symbolic-control approach presented in the cited paper. The Python modules, experiment scripts, tests, and supporting technical documentation form an independent research and engineering implementation of the methods studied in that publication.

The original article is the scientific source for the mathematical framework and the two case studies. The code in this repository is the author's implementation of selected components of that framework; it should not be confused with source code supplied by the paper's authors.

## Scope and scientific fidelity

The implementation covers the following elements:

1. Discrete-time dynamics with compact state and action spaces and Lipschitz bounds (Section III).
2. State/action interval quantization and construction of a symbolic transition relation using a Lipschitz reachable enclosure (Section IV, equations (7)–(9)).
3. Lower and upper reward envelopes and nondeterministic successor sets.
4. Lower and upper Bellman/Q-value updates (Section V and Section VI).
5. Extraction of lower- and upper-table greedy policies (Section VII).
6. The Mountain Car and controlled Van der Pol case-study dynamics (Section VIII).

**This repository does not claim an exact numerical reproduction of all results in the paper.** The article does not specify every detail needed to regenerate all plots and tables uniquely. Unresolved items—including numeric initial conditions, random seeds, episode settings, and some discretization conventions—are recorded in `docs/reproducibility_audit.md`. The current implementation should therefore be described as an independent, traceable implementation baseline.

## Author's implementation choices

The paper's equations (8)–(9) define successors through a center prediction expanded by a Lipschitz infinity-norm bound. In this implementation, the enclosure is represented by a conservative axis-aligned box, and each symbolic cell intersecting that box is included as a successor. This is a computational representation of the enclosure; its assumptions and conventions are documented in `docs/article_traceability.md`.

The lower Q-table uses a minimum over symbolic successors, while the upper Q-table uses a maximum over successors; both include maximization over admissible next actions. During rollout, one successor is sampled from the current symbolic successor set. These implementation conventions are stated explicitly so that the code can be reviewed and compared with the source algorithm.

## Repository structure

- `src/symbolic_q_learning/model.py`: interval partitions and symbolic transition construction.
- `src/symbolic_q_learning/learning.py`: lower/upper Q-table learning and policy extraction.
- `src/symbolic_q_learning/cases.py`: Mountain Car and Van der Pol dynamics and parameters.
- `src/symbolic_q_learning/uniform_baseline.py`: center-representative uniform Q-learning baseline.
- `experiments/mountain_car.py`: Mountain Car experiment configuration and runner.
- `experiments/van_der_pol.py`: Van der Pol experiment configuration and runner.
- `tests/`: core unit tests.
- `docs/article_traceability.md`: mapping between article sections/equations and implementation files.
- `docs/reproducibility_audit.md`: reported settings, unresolved details, and reproducibility limitations.

## Installation and tests

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -e '.[test]'
pytest -q
```

## Citation

If you use this implementation, cite both the original scientific article and this repository, identifying the code as an independent implementation by Amine Khourdouch.

```bibtex
@article{belamfedel2024discretize,
  title   = {How to discretize continuous state-action spaces in Q-learning: A symbolic control approach},
  author  = {Belamfedel Alaoui, Sadek and Saoud, Adnane},
  journal = {arXiv preprint arXiv:2406.01548},
  year    = {2024},
  doi     = {10.48550/arXiv.2406.01548}
}
```

## Current status

The repository is an author's implementation baseline with core unit tests. It is not yet a complete reproduction of all paper figures, numerical tables, theorem checks, or the Algorithm 2 comparison. Before describing a result as reproduced, the corresponding experiment must be validated against the paper and its run configuration and raw outputs must be archived. See `docs/reproducibility_audit.md`.

## Authorship and documentation

The implementation and experiment code in this repository are attributed to **Amine Khourdouch**. Source files are documented in a conventional software-engineering style, with comments explaining the mathematical or computational decisions relevant to each module. No claim is made about the provenance of individual lines beyond this stated authorship and responsibility for the repository.
