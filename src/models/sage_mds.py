import torch

from .agent1_hamilton_packing import (
    HamiltonPackingAgent
)

from .agent2_cross_document import (
    CrossDocumentAggregationAgent
)

from .agent3_faithful_generator import (
    FaithfulGeneratorAgent
)

class SAGEMDS:

    def __init__(
        self,
        max_tokens=300,
        embedding_dim=768,
        num_heads=8,
        generator_type="bart",
        device=None,
        generator_agent=None
    ):

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # ---------------------------------
        # Agent 1: Hamilton Packing
        # ---------------------------------

        self.agent1 = HamiltonPackingAgent(
            max_tokens=max_tokens,
            device=self.device
        )

        # ---------------------------------
        # Agent 2: Cross Document Aggregation
        # ---------------------------------

        self.agent2 = CrossDocumentAggregationAgent(
            embedding_dim=embedding_dim,
            num_heads=num_heads
        ).to(self.device)

        # ---------------------------------
        # Agent 3: Faithful Generator
        # ---------------------------------

        if generator_agent is not None:

            self.agent3 = generator_agent

        else:

            self.agent3 = FaithfulGeneratorAgent(
                model_type=generator_type,
                device=self.device
            )

        self.max_tokens = max_tokens
        self.embedding_dim = embedding_dim

    # -------------------------------------
    # STEP 1: Validate Input
    # -------------------------------------

    def validate_documents(self, documents):

        if isinstance(documents, str):
            documents = [documents]

        if not isinstance(documents, list):
            raise TypeError(
                "Documents must be a string or list of strings."
            )

        documents = [
            document.strip()
            for document in documents
            if isinstance(document, str) and document.strip()
        ]

        if not documents:
            raise ValueError(
                "At least one non-empty document is required."
            )

        return documents

    # -------------------------------------
    # STEP 2: Agent 1 - Hamilton Packing
    # -------------------------------------

    def run_agent1(self, documents):

        result = self.agent1.pack(documents)

        selected_sentences = result[
            "selected_sentences"
        ]

        if not selected_sentences:
            raise RuntimeError(
                "Agent 1 could not select any sentences."
            )

        return result

    # -------------------------------------
    # STEP 3: Agent 2 - Cross Document
    # Aggregation
    # -------------------------------------

    def run_agent2(
        self,
        agent1_result,
        sentence_embeddings
    ):

        selected_sentences = agent1_result[
            "selected_sentences"
        ]

        selected_indices = agent1_result[
            "selected_indices"
        ]

        original_state = agent1_result["state"]

        if sentence_embeddings.ndim != 2:
            raise ValueError(
                "Sentence embeddings must be a 2D tensor."
            )

        if sentence_embeddings.shape[0] != original_state.num_sentences:
            raise ValueError(
                "Embedding count must match Agent 1 sentence count."
            )

        if sentence_embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Expected embedding dimension {self.embedding_dim}, "
                f"received {sentence_embeddings.shape[1]}."
            )

        # Select embeddings corresponding to Agent 1 output.
        selected_embeddings = sentence_embeddings[
            selected_indices
        ]

        # Recover document IDs for selected sentences.
        _, document_ids = self.agent1.split_sentences(
            self._current_documents
        )

        selected_document_ids = [
            document_ids[index]
            for index in selected_indices
        ]

        # Build Agent 2 state.
        aggregation_state = self.agent2.build_state(
            sentences=selected_sentences,
            embeddings=selected_embeddings.to(self.device),
            document_ids=selected_document_ids
        )

        result = self.agent2(
            aggregation_state
        )

        return result

    # -------------------------------------
    # STEP 4: Agent 3 - Faithful Generation
    # -------------------------------------

    def run_agent3(self, agent2_result):

        context = agent2_result[
            "unified_context"
        ]

        result = self.agent3.generate_summary(
            context
        )

        return result

    # -------------------------------------
    # STEP 5: Complete SAGE-MDS Pipeline
    # -------------------------------------

    def summarize(
        self,
        documents,
        sentence_embeddings
    ):

        documents = self.validate_documents(
            documents
        )

        self._current_documents = documents

        # Agent 1
        agent1_result = self.run_agent1(
            documents
        )

        # Agent 2
        agent2_result = self.run_agent2(
            agent1_result,
            sentence_embeddings
        )

        # Agent 3
        agent3_result = self.run_agent3(
            agent2_result
        )

        return {

            "generated_summary": agent3_result["summary"],

            "agent1": {
                "selected_sentences":
                    agent1_result["selected_sentences"],

                "used_tokens":
                    agent1_result["used_tokens"],

                "reward":
                    agent1_result["reward_details"]
            },

            "agent2": {
                "unified_context":
                    agent2_result["unified_context"],

                "aligned_entities":
                    agent2_result["aligned_entities"],

                "contradictions":
                    agent2_result["contradictions"],

                "aggregated_embeddings":
                    agent2_result["aggregated_embeddings"]
            },

            "agent3": {
                "validation":
                    agent3_result["validation"],

                "self_healing":
                    agent3_result["self_healing"]
            }

        }


# -----------------------------------------
# Example Usage
# -----------------------------------------

if __name__ == "__main__":

    print("Initializing SAGE-MDS...")

    documents = [

        """
        Artificial intelligence is transforming healthcare.
        Machine learning helps doctors identify diseases.
        AI systems can analyze medical images.
        """,

        """
        Deep learning is increasingly used in medical diagnosis.
        AI technology helps improve healthcare efficiency.
        Machine learning supports clinical decision making.
        """

    ]

    # Demonstration only:
    # Replace these with actual embeddings generated
    # by the project's BERT embedding module.

    from models.agent1_hamilton_packing import (
        HamiltonPackingAgent
    )

    temporary_agent = HamiltonPackingAgent()

    state = temporary_agent.build_state(documents)

    sentence_embeddings = torch.randn(
        state.num_sentences,
        768
    )

    model = SAGEMDS(
        max_tokens=300,
        embedding_dim=768,
        num_heads=8,
        generator_type="bart"
    )

    results = model.summarize(
        documents,
        sentence_embeddings
    )

    print("\n========== SAGE-MDS RESULT ==========")

    print("\nGenerated Summary:")
    print(results["generated_summary"])

    print("\nAgent 1 Reward:")
    print(results["agent1"]["reward"])

    print("\nAgent 2 Entities:")
    print(results["agent2"]["aligned_entities"])

    print("\nAgent 2 Contradictions:")
    print(results["agent2"]["contradictions"])

    print("\nAgent 3 Validation:")
    print(results["agent3"]["validation"])