"""
Inference Module
Week 7-8: Cache Manager and Inference Pipeline

Provides efficient expert loading and inference execution.
"""

from .cache_manager import CacheManager, CacheStatistics
from .edgemoe_pipeline import EdgeMoEPipeline, DomainRouter

__all__ = ['CacheManager', 'CacheStatistics', 'EdgeMoEPipeline', 'DomainRouter']
