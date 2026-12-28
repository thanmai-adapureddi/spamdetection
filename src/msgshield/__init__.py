"""MsgShield: Explainable SMS Spam & Risk Signal Analyzer."""

from msgshield.config import ProjectConfig, get_project_root, load_config
from msgshield.predictor import AnalysisResult, SpamAnalyzer
from msgshield.signals import SIGNAL_CATALOG, SignalDetection, detect_risk_signals

__all__ = [
    "AnalysisResult",
    "ProjectConfig",
    "SIGNAL_CATALOG",
    "SignalDetection",
    "SpamAnalyzer",
    "detect_risk_signals",
    "get_project_root",
    "load_config",
]
