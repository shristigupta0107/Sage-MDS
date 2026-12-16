from pathlib import Path
from main import load_embedding_model, run_pipeline


def main():

    print("\n" + "=" * 65)
    print("              SAGE-MDS PIPELINE DIAGNOSTICS")
    print("=" * 65)

    # 1. Load input documents
    input_path = Path("data/sample_input.txt")

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    text = input_path.read_text(encoding="utf-8")

    documents = [
        doc.strip()
        for doc in text.split("\n\n")
        if doc.strip()
    ]

    print(f"\nInput Documents: {len(documents)}")

    # 2. Load embedding model
    embedding_model = load_embedding_model(
        "sentence-transformers/all-mpnet-base-v2"
    )

    # 3. Execute pipeline
    result = run_pipeline(documents, embedding_model)

    # 4. Agent 1
    print("\n" + "-" * 65)
    print("AGENT 1: HAMILTON PACKING")
    print("-" * 65)

    agent1 = result["agent1"]

    print("Selected Sentences:")
    for sentence in agent1["selected_sentences"]:
        print(" -", sentence)

    print("Used Tokens:", agent1["used_tokens"])
    print("Reward:", agent1["reward"])

    # 5. Agent 2
    print("\n" + "-" * 65)
    print("AGENT 2: CROSS-DOCUMENT AGGREGATION")
    print("-" * 65)

    agent2 = result["agent2"]

    print("Unified Context:", agent2["unified_context"])
    print("Aligned Entities:", agent2["aligned_entities"])
    print("Contradictions:", agent2["contradictions"])

    print(
        "Aggregated Embeddings Shape:",
        agent2["aggregated_embeddings"].shape
    )

    # 6. Agent 3
    print("\n" + "-" * 65)
    print("AGENT 3: FAITHFUL GENERATOR")
    print("-" * 65)

    agent3 = result["agent3"]

    print("Validation:", agent3["validation"])
    print("Self Healing:", agent3["self_healing"])

    # 7. Final summary
    print("\n" + "=" * 65)
    print("FINAL GENERATED SUMMARY")
    print("=" * 65)

    print(result["generated_summary"])

    # 8. Save diagnostic output
    output_path = Path("outputs/diagnostic_report.txt")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        file.write("SAGE-MDS DIAGNOSTIC REPORT\n\n")
        file.write("FINAL SUMMARY:\n")
        file.write(result["generated_summary"])

    print("\nDiagnostic report saved:", output_path)
    print("\nSAGE-MDS DIAGNOSTIC COMPLETED!")


if __name__ == "__main__":
    main()