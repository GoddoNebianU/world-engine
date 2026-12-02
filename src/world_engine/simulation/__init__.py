"""场景模拟子包：提供「意图汇总 → 叙事生成 → 并行审校与状态提取」的完整管线。"""

from world_engine.simulation.intentions import IntentionBundle
from world_engine.simulation.pipeline import SimulationPipeline

__all__ = ["IntentionBundle", "SimulationPipeline"]
