from pathlib import Path
from main import load_embedding_model, run_pipeline

# Read sample documents
input_path = Path("data/sample_input.txt")
text = input_path.read_text(encoding="utf-8")

documents = [
    doc.strip()
    for doc in text.split("\n\n")
    if doc.strip()
]

# Load embedding model
embedding_model = load_embedding_model(
    "sentence-transformers/all-mpnet-base-v2"
)

# Execute pipeline
result = run_pipeline(documents, embedding_model)

# Agent 1
print("\n========== AGENT 1 ==========")
print("Selected Sentences:", result["agent1"]["selected_sentences"])
print("Used Tokens:", result["agent1"]["used_tokens"])
print("Reward:", result["agent1"]["reward"])

# Agent 2
print("\n========== AGENT 2 ==========")
print("Unified Context:", result["agent2"]["unified_context"])
print("Entities:", result["agent2"]["aligned_entities"])
print("Contradictions:", result["agent2"]["contradictions"])
print("Embedding Shape:", result["agent2"]["aggregated_embeddings"].shape)

# Agent 3
print("\n========== AGENT 3 ==========")
print("Validation:", result["agent3"]["validation"])
print("Self Healing:", result["agent3"]["self_healing"])

# Final summary
print("\n========== FINAL SUMMARY ==========")
print(result["generated_summary"])

print("\nDIAGNOSTIC TEST COMPLETED!")