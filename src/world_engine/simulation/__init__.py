"""场景模拟子包：提供「意图汇总 → 场景裁决 → 准入后成文」的完整管线。"""

from world_engine.simulation.intentions import IntentionBundle
from world_engine.simulation.pipeline import SimulationPipeline

__all__ = ["IntentionBundle", "SimulationPipeline"]
