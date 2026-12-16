from src.models.agent1_hamilton_packing.agent import HamiltonPackingAgent
from src.models.agent2_cross_document.agent import CrossDocumentAgent
from src.models.agent3_faithful_generator.agent import FaithfulGeneratorAgent

class MultiAgentCoordinator:
    def __init__(self,token_budget=900,use_transformer=False,model_name="facebook/bart-base"):
        self.agent1=HamiltonPackingAgent(token_budget=token_budget)
        self.agent2=CrossDocumentAgent()
        self.agent3=FaithfulGeneratorAgent(use_transformer,model_name)
    def run(self,documents):
        from src.data.sentence_splitter import split_documents
        groups=split_documents(documents)
        packed=self.agent1.run(groups)
        # Preserve document grouping for cross-document reasoning; pass all sentences plus packed evidence.
        selected=set(packed["indices"])
        flat=[s for g in groups for s in g]
        selected_sentences=[flat[i] for i in sorted(selected)]
        evidence=self.agent2.run([selected_sentences])
        summary=self.agent3.run(evidence["evidence"])
        return {"summary":summary,"packed_sentences":selected_sentences,
                "entity_map":evidence["entity_map"],
                "possible_contradictions":evidence["possible_contradictions"]}