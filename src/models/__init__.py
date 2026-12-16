"""
SAGE-MDS Model Package

Contains three collaborative agents:
1. Hamilton Packing Agent
2. Cross-Document Aggregation Agent
3. Faithful Generator Agent
"""

from .agent1_hamilton_packing import (
    HamiltonPackingAgent,
    PackingState,
    Actor,
    Critic,
    HamiltonPackingPolicy,
    HamiltonPackingReward,
    SalienceScorer
)

from .agent2_cross_document import ( 
    CrossDocumentAggregationAgent,
    AggregationState,
    CrossDocumentAttention,
    EntityAlignment,
    ContradictionDetector,
    PDRoPE
)

from .agent3_faithful_generator import (
    FaithfulGeneratorAgent,
    BARTSummarizer,
    PEGASUSSummarizer,
    SummaryDecoder,
    SelfHealingGenerator,
    TokenGenerator
)

__all__ = [
    # Agent 1
    "HamiltonPackingAgent",
    "PackingState",
    "Actor",
    "Critic",
    "HamiltonPackingPolicy",
    "HamiltonPackingReward",
    "SalienceScorer",

    # Agent 2
    "CrossDocumentAggregationAgent",
    "AggregationState",
    "CrossDocumentAttention",
    "EntityAlignment",
    "ContradictionDetector",
    "PDRoPE",

    # Agent 3
    "FaithfulGeneratorAgent",
    "BARTSummarizer",
    "PEGASUSSummarizer",
    "SummaryDecoder",
    "SelfHealingGenerator",
    "TokenGenerator"
]