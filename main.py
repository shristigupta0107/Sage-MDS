import argparse
from pathlib import Path
from src.utils.config import load_config
from src.utils.seed import set_seed
from src.models.sage_mds import SAGEMDS
from src.utils.helpers import save_json

def demo():
    docs=[
        "Researchers announced a new battery design on Monday. The battery stores more energy and charges faster.",
        "The company said the prototype completed safety testing. Independent validation is still pending.",
        "The design uses a silicon-based anode. The team plans larger trials next year."
    ]
    cfg=load_config()
    model=SAGEMDS(cfg)
    result=model.summarize(docs)
    print("\nDEMO SUMMARY\n",result["summary"])
    print("\nPOSSIBLE CONTRADICTIONS\n",result["possible_contradictions"])

def run_dataset(dataset,split,limit,output):
    from src.data.dataset_loader import load_dataset_splits
    from src.data.preprocessing import preprocess_record
    cfg=load_config(); model=SAGEMDS(cfg)
    rows=load_dataset_splits(dataset)[split]
    results=[]
    for i in range(min(limit,len(rows))):
        record=preprocess_record(rows[i],dataset)
        result=model.summarize(record["documents"])
        results.append({"index":i,"prediction":result["summary"],"reference":record["summary"],
                        "packed_sentences":result["packed_sentences"],
                        "possible_contradictions":result["possible_contradictions"]})
    save_json(results,output)
    print(f"Saved {len(results)} predictions to {output}")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--demo",action="store_true")
    p.add_argument("--dataset",choices=["multi_news","cnn_dailymail"],default="multi_news")
    p.add_argument("--split",default="validation")
    p.add_argument("--limit",type=int,default=5)
    p.add_argument("--output",default="results/summaries/predictions.json")
    a=p.parse_args()
    cfg=load_config(); set_seed(cfg.get("runtime",{}).get("seed",42))
    if a.demo: demo()
    else: run_dataset(a.dataset,a.split,a.limit,a.output)
