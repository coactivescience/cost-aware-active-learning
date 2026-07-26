"""
Coactive learning: cost-aware active learning for autonomous materials discovery.

A dependency-light (NumPy-only) reference implementation of the framework in
Ray & Srinivas, "Cost-Aware Active Learning for Autonomous Materials Discovery:
Unifying Noisy Hypothesis Identification and No-Regret Optimization."

The framework couples two foundational results:

  * EC^2 / adaptive-submodular noisy Bayesian active learning (Golovin, Krause
    & Ray, 2010) for the DISCOVERY phase, which identifies the decision region
    (target metal + reagent chemistry) to commit to; and
  * GP-UCB no-regret Gaussian-process optimization (Srinivas, Krause, Kakade &
    Seeger, 2010) for the OPTIMIZATION phase, which tunes the committed chemistry.

The two stages are priced explicitly; their stage-specific utilities are not
directly compared (different units). Initialization uses a center-biased design.
"""
from .gp import GaussianProcess
from .ec2 import EC2Selector
from . import acquisition
from . import simulators
from .campaign import Method, METHODS, run_campaign

__version__ = "0.1.0"
__all__ = ["GaussianProcess", "EC2Selector", "acquisition", "simulators",
           "Method", "METHODS", "run_campaign", "__version__"]
