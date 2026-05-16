"""CXR Intelligence: report generation and RAG QA for chest X-rays."""

__version__ = "0.1.0"

from cxr_intelligence.config import offline_mode, setup_hf

__all__ = ["__version__", "offline_mode", "setup_hf"]
