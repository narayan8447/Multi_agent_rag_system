"""
Standalone RAG Evaluation Runner

This script works around Pinecone plugin conflicts by importing at the function level.
"""

import os
import sys
import json
import warnings
from pathlib import Path

# Suppress all warnings before any imports
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'

# Project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def run_evaluation(limit=None, k_values=[3, 5, 10, 20], verbose=False):
    """Run the evaluation with lazy imports."""
    
    # Lazy import to avoid loading Pinecone at module level
    import numpy as np
    from datetime import datetime
    
    # Load ground truth
    ground_truth_path = project_root / "reports" / "rag_evaluation" / "ibm_rag_ground_truth.json"
    with open(ground_truth_path, 'r', encoding='utf-8') as f:
        ground_truth_data = json.load(f)
    
    print(f"✓ Loaded {len(ground_truth_data)} ground truth questions")
    
    # Try to import Pinecone functions
    try:
        from src.genai.retrivel.pince_ret import query_pinecone, get_all_namespaces
        print("✓ Pinecone import successful!")
        
        # Auto-detect namespace
        all_namespaces = get_all_namespaces()
        ibm_namespaces = [ns for ns in all_namespaces if 'ibm' in ns.lower()]
        
        if not ibm_namespaces:
            print(f"✗ No IBM namespace found. Available: {all_namespaces}")
            return None
        
        namespace = ibm_namespaces[0]
        print(f"✓ Using namespace: {namespace}")
        
    except Exception as e:
        print(f"✗ Error importing Pinecone: {e}")
        return None
    
    # Run evaluation
    results = {
        "timestamp": datetime.now().isoformat(),
        "namespace": namespace,
        "k_values": k_values,
        "per_query_results": [],
        "aggregate_statistics": {}
    }
    
    data_to_evaluate = ground_truth_data[:limit] if limit else ground_truth_data
    
    print(f"\n{'='*80}")
    print(f"Starting Evaluation - {len(data_to_evaluate)} queries")
    print(f"{'='*80}\n")
    
    for idx, item in enumerate(data_to_evaluate, 1):
        question = item['question']
        ground_truth_chunks = item['chunk_ids']
        
        print(f"[{idx}/{len(data_to_evaluate)}] {question[:70]}...")
        
        try:
            # Retrieve chunks
            max_k = max(k_values)
            retrieved = query_pinecone(question, namespace, top_k=max_k)
            retrieved_ids = [r['id'] for r in retrieved] if retrieved else []
            
            if verbose:
                print(f"  Ground Truth: {ground_truth_chunks}")
                print(f"  Retrieved (top {min(5, len(retrieved_ids))}): {retrieved_ids[:5]}")
            
            # Calculate metrics for each K
            metrics = {}
            for k in k_values:
                top_k_ids = set(retrieved_ids[:k])
                relevant_set = set(ground_truth_chunks)
                
                num_relevant_retrieved = len(top_k_ids & relevant_set)
                
                # Precision@K
                precision = num_relevant_retrieved / k if k > 0 else 0.0
                
                # Recall@K
                recall = num_relevant_retrieved / len(relevant_set) if len(relevant_set) > 0 else 0.0
                
                # F1@K
                f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
                
                metrics[f"precision@{k}"] = precision
                metrics[f"recall@{k}"] = recall
                metrics[f"f1@{k}"] = f1
                
                if verbose:
                    print(f"  K={k}: P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}")
            
            results["per_query_results"].append({
                "question": question,
                "ground_truth_chunks": ground_truth_chunks,
                "retrieved_chunks": retrieved_ids,
                "metrics": metrics
            })
            
        except Exception as e:
            print(f"  ✗ Error: {e}")
            results["per_query_results"].append({
                "question": question,
                "ground_truth_chunks": ground_truth_chunks,
                "error": str(e),
                "metrics": {}
            })
    
    # Calculate aggregate statistics
    print(f"\n{'='*80}")
    print("Calculating aggregate statistics...")
    print(f"{'='*80}\n")
    
    for k in k_values:
        precision_scores = []
        recall_scores = []
        f1_scores = []
        
        for result in results["per_query_results"]:
            if "error" not in result:
                metrics = result.get("metrics", {})
                precision_scores.append(metrics.get(f"precision@{k}", 0.0))
                recall_scores.append(metrics.get(f"recall@{k}", 0.0))
                f1_scores.append(metrics.get(f"f1@{k}", 0.0))
        
        results["aggregate_statistics"][f"precision@{k}"] = {
            "mean": float(np.mean(precision_scores)) if precision_scores else 0.0,
            "median": float(np.median(precision_scores)) if precision_scores else 0.0,
            "std": float(np.std(precision_scores)) if precision_scores else 0.0,
            "min": float(np.min(precision_scores)) if precision_scores else 0.0,
            "max": float(np.max(precision_scores)) if precision_scores else 0.0,
        }
        
        results["aggregate_statistics"][f"recall@{k}"] = {
            "mean": float(np.mean(recall_scores)) if recall_scores else 0.0,
            "median": float(np.median(recall_scores)) if recall_scores else 0.0,
            "std": float(np.std(recall_scores)) if recall_scores else 0.0,
            "min": float(np.min(recall_scores)) if recall_scores else 0.0,
            "max": float(np.max(recall_scores)) if recall_scores else 0.0,
        }
        
        results["aggregate_statistics"][f"f1@{k}"] = {
            "mean": float(np.mean(f1_scores)) if f1_scores else 0.0,
            "median": float(np.median(f1_scores)) if f1_scores else 0.0,
            "std": float(np.std(f1_scores)) if f1_scores else 0.0,
            "min": float(np.min(f1_scores)) if f1_scores else 0.0,
            "max": float(np.max(f1_scores)) if f1_scores else 0.0,
        }
    
    # Save results
    output_dir = project_root / "reports" / "rag_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    json_path = output_dir / "evaluation_results.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f"✓ Results saved to: {json_path}")
    
    # Print summary
    print(f"\n{'='*80}")
    print("EVALUATION SUMMARY")
    print(f"{'='*80}")
    for k in k_values:
        stats = results['aggregate_statistics']
        print(f"\nK={k}:")
        print(f"  Precision@{k}: {stats[f'precision@{k}']['mean']:.3f} (±{stats[f'precision@{k}']['std']:.3f})")
        print(f"  Recall@{k}: {stats[f'recall@{k}']['mean']:.3f} (±{stats[f'recall@{k}']['std']:.3f})")
        print(f"  F1@{k}: {stats[f'f1@{k}']['mean']:.3f} (±{stats[f'f1@{k}']['std']:.3f})")
    print(f"\n{'='*80}\n")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run RAG evaluation')
    parser.add_argument('--limit', type=int, default=None, help='Limit number of queries')
    parser.add_argument('--k', nargs='+', type=int, default=[3, 5, 10, 20], help='K values')
    parser.add_argument('--verbose', action='store_true', help='Verbose output')
    
    args = parser.parse_args()
    
    run_evaluation(limit=args.limit, k_values=args.k, verbose=args.verbose)
