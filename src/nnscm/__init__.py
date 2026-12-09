"""nnscm: neural-network synthetic control with fPCA donor selection."""

from .clustering import ClusteringResult, select_clusters
from .data import build_functional_array, build_outcome_wide
from .donors import DonorSelector
from .fpca import FunctionalPCA
from .model import NNSCM, NNSCMModel
from .pipeline import NNSCMPipeline

__version__ = "0.1.0"

__all__ = [
    "NNSCMPipeline",
    "DonorSelector",
    "FunctionalPCA",
    "NNSCMModel",
    "NNSCM",
    "ClusteringResult",
    "select_clusters",
    "build_functional_array",
    "build_outcome_wide",
]
