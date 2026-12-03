"""Ag:SiOx memristor reservoir computing for event-camera data.

events -> encoder -> Ag:SiOx reservoir -> linear readout
"""

from .device import AgSiOxParams
from .encoder import EncoderConfig, encode
from .pipeline import FeatureSet, build_feature_sets, compute_features
from .readout import evaluate
from .reservoir import AgSiOxReservoir

__all__ = ["AgSiOxParams", "EncoderConfig", "encode", "AgSiOxReservoir",
           "FeatureSet", "build_feature_sets", "compute_features", "evaluate"]
