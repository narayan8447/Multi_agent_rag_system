"""
RAG Retrieval Evaluation Script

Evaluates the retrieval quality of the RAG pipeline using:
- Precision@K: % of retrieved chunks that are relevant
- Recall@K: % of relevant chunks that were retrieved  
- F1@K: Harmonic mean of Precision and Recall

Based on methodology from:
https://towardsdatascience.com/how-to-evaluate-retrieval-quality-in-rag-pipelines-precisionk-recallk-and-f1k/
"""

import os
import sys
import json
import argparse
import warnings
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from datetime import datetime

# Suppress Pinecone deprecated plugin warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', message='.*pinecone-plugin.*')

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.genai.retrivel.pince_ret import query_pinecone, get_all_namespaces


def load_ground_truth(file_path: str) -> List[Dict]:
    """
    Load ground truth dataset from JSON file.
    
    Args:
        file_path: Path to ground truth JSON file
        
    Returns:
        List of dictionaries with 'question' and 'chunk_ids' keys
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"✓ Loaded {len(data)} ground truth questions from {file_path}")
    return data


def calculate_precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """
    Calculate Precision@K: # of relevant chunks in top-K / K
    
    "Out of the K items we retrieved, how many are correct?"
    
    Args:
        retrieved_ids: List of retrieved chunk IDs (ordered by relevance)
        relevant_ids: List of ground truth relevant chunk IDs
        k: Number of top results to consider
        
    Returns:
        Precision@K score (0.0 to 1.0)
    """
    if k == 0:
        return 0.0
    
    top_k_retrieved = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    
    num_relevant_retrieved = len(top_k_retrieved & relevant_set)
    precision = num_relevant_retrieved / k
    
    return precision


def calculate_recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """
    Calculate Recall@K: # of relevant chunks in top-K / total # of relevant chunks
    
    "Out of all the items that exist, how many did we get?"
    
    Args:
        retrieved_ids: List of retrieved chunk IDs (ordered by relevance)
        relevant_ids: List of ground truth relevant chunk IDs
        k: Number of top results to consider
        
    Returns:
        Recall@K score (0.0 to 1.0)
    """
    if len(relevant_ids) == 0:
        return 0.0
    
    top_k_retrieved = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    
    num_relevant_retrieved = len(top_k_retrieved & relevant_set)
    recall = num_relevant_retrieved / len(relevant_set)
    
    return recall


def calculate_f1_at_k(precision: float, recall: float) -> float:
    """
    Calculate F1@K: harmonic mean of Precision@K and Recall@K
    
    F1@K = 2 * (Precision@K * Recall@K) / (Precision@K + Recall@K)
    
    Args:
        precision: Precision@K score
        recall: Recall@K score
        
    Returns:
        F1@K score (0.0 to 1.0)
    """
    if precision + recall == 0:
        return 0.0
    
    f1 = 2 * (precision * recall) / (precision + recall)
    return f1


def retrieve_chunks(query: str, namespace: str, top_k: int) -> Tuple[List[str], List[Dict]]:
    """
    Retrieve chunks from Pinecone for a given query.
    
    Args:
        query: Search query
        namespace: Pinecone namespace to search
        top_k: Number of chunks to retrieve
        
    Returns:
        Tuple of (list of chunk IDs, list of full results with metadata)
    """
    results = query_pinecone(query, namespace, top_k=top_k)
    
    if not results:
        return [], []
    
    chunk_ids = [r['id'] for r in results]
    return chunk_ids, results


def evaluate_single_query(
    question: str,
    ground_truth_chunks: List[str],
    namespace: str,
    k_values: List[int],
    verbose: bool = False
) -> Dict:
    """
    Evaluate retrieval for a single query across different K values.
    
    Args:
        question: The query question
        ground_truth_chunks: List of relevant chunk IDs from ground truth
        namespace: Pinecone namespace to search
        k_values: List of K values to evaluate (e.g., [3, 5, 10])
        verbose: Whether to print detailed results
        
    Returns:
        Dictionary with metrics for each K value
    """
    max_k = max(k_values)
    
    # Retrieve chunks
    retrieved_ids, retrieved_results = retrieve_chunks(question, namespace, max_k)
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"Question: {question}")
        print(f"Ground Truth Chunks: {ground_truth_chunks}")
        print(f"Retrieved Chunks (top {max_k}): {retrieved_ids[:max_k]}")
    
    # Calculate metrics for each K
    metrics = {}
    for k in k_values:
        precision = calculate_precision_at_k(retrieved_ids, ground_truth_chunks, k)
        recall = calculate_recall_at_k(retrieved_ids, ground_truth_chunks, k)
        f1 = calculate_f1_at_k(precision, recall)
        
        metrics[f"precision@{k}"] = precision
        metrics[f"recall@{k}"] = recall
        metrics[f"f1@{k}"] = f1
        
        if verbose:
            print(f"\nMetrics @K={k}:")
            print(f"  Precision@{k}: {precision:.3f}")
            print(f"  Recall@{k}: {recall:.3f}")
            print(f"  F1@{k}: {f1:.3f}")
    
    return {
        "question": question,
        "ground_truth_chunks": ground_truth_chunks,
        "retrieved_chunks": retrieved_ids,
        "metrics": metrics
    }


def evaluate_retrieval(
    ground_truth_data: List[Dict],
    namespace: str,
    k_values: List[int] = [3, 5, 10, 20],
    limit: Optional[int] = None,
    verbose: bool = False
) -> Dict:
    """
    Evaluate retrieval across all ground truth questions.
    
    Args:
        ground_truth_data: List of ground truth Q&A pairs
        namespace: Pinecone namespace to search
        k_values: List of K values to evaluate
        limit: Optional limit on number of questions to evaluate
        verbose: Whether to print detailed results
        
    Returns:
        Dictionary with per-query results and aggregate statistics
    """
    print(f"\n{'='*80}")
    print(f"Starting RAG Retrieval Evaluation")
    print(f"{'='*80}")
    print(f"Namespace: {namespace}")
    print(f"K values: {k_values}")
    print(f"Total questions: {len(ground_truth_data) if not limit else min(limit, len(ground_truth_data))}")
    print(f"{'='*80}\n")
    
    results = []
    
    # Limit evaluation if specified
    data_to_evaluate = ground_truth_data[:limit] if limit else ground_truth_data
    
    for idx, item in enumerate(data_to_evaluate, 1):
        question = item['question']
        ground_truth_chunks = item['chunk_ids']
        
        print(f"[{idx}/{len(data_to_evaluate)}] Evaluating: {question[:80]}...")
        
        try:
            result = evaluate_single_query(
                question,
                ground_truth_chunks,
                namespace,
                k_values,
                verbose=verbose
            )
            results.append(result)
        except Exception as e:
            print(f"  ✗ Error evaluating question: {e}")
            results.append({
                "question": question,
                "ground_truth_chunks": ground_truth_chunks,
                "error": str(e),
                "metrics": {}
            })
    
    # Calculate aggregate statistics
    aggregate_stats = calculate_aggregate_stats(results, k_values)
    
    return {
        "timestamp": datetime.now().isoformat(),
        "namespace": namespace,
        "k_values": k_values,
        "total_questions": len(results),
        "per_query_results": results,
        "aggregate_statistics": aggregate_stats
    }


def calculate_aggregate_stats(results: List[Dict], k_values: List[int]) -> Dict:
    """
    Calculate aggregate statistics across all queries.
    
    Args:
        results: List of per-query results
        k_values: List of K values
        
    Returns:
        Dictionary with mean, median, std for each metric
    """
    import numpy as np
    
    stats = {}
    
    for k in k_values:
        precision_scores = []
        recall_scores = []
        f1_scores = []
        
        for result in results:
            if "error" not in result:
                metrics = result.get("metrics", {})
                precision_scores.append(metrics.get(f"precision@{k}", 0.0))
                recall_scores.append(metrics.get(f"recall@{k}", 0.0))
                f1_scores.append(metrics.get(f"f1@{k}", 0.0))
        
        stats[f"precision@{k}"] = {
            "mean": float(np.mean(precision_scores)) if precision_scores else 0.0,
            "median": float(np.median(precision_scores)) if precision_scores else 0.0,
            "std": float(np.std(precision_scores)) if precision_scores else 0.0,
            "min": float(np.min(precision_scores)) if precision_scores else 0.0,
            "max": float(np.max(precision_scores)) if precision_scores else 0.0,
        }
        
        stats[f"recall@{k}"] = {
            "mean": float(np.mean(recall_scores)) if recall_scores else 0.0,
            "median": float(np.median(recall_scores)) if recall_scores else 0.0,
            "std": float(np.std(recall_scores)) if recall_scores else 0.0,
            "min": float(np.min(recall_scores)) if recall_scores else 0.0,
            "max": float(np.max(recall_scores)) if recall_scores else 0.0,
        }
        
        stats[f"f1@{k}"] = {
            "mean": float(np.mean(f1_scores)) if f1_scores else 0.0,
            "median": float(np.median(f1_scores)) if f1_scores else 0.0,
            "std": float(np.std(f1_scores)) if f1_scores else 0.0,
            "min": float(np.min(f1_scores)) if f1_scores else 0.0,
            "max": float(np.max(f1_scores)) if f1_scores else 0.0,
        }
    
    return stats


def generate_report(evaluation_results: Dict, output_path: str):
    """
    Generate a human-readable markdown report.
    
    Args:
        evaluation_results: Results from evaluate_retrieval()
        output_path: Path to save the markdown report
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("# RAG Retrieval Evaluation Report\n\n")
        
        # Metadata
        f.write(f"**Generated**: {evaluation_results['timestamp']}\n\n")
        f.write(f"**Namespace**: `{evaluation_results['namespace']}`\n\n")
        f.write(f"**Total Questions Evaluated**: {evaluation_results['total_questions']}\n\n")
        f.write(f"**K Values**: {evaluation_results['k_values']}\n\n")
        
        f.write("---\n\n")
        
        # Aggregate Statistics
        f.write("## Aggregate Statistics\n\n")
        
        stats = evaluation_results['aggregate_statistics']
        k_values = evaluation_results['k_values']
        
        # Create table
        f.write("| Metric | Mean | Median | Std Dev | Min | Max |\n")
        f.write("|--------|------|--------|---------|-----|-----|\n")
        
        for k in k_values:
            for metric_type in ["precision", "recall", "f1"]:
                metric_key = f"{metric_type}@{k}"
                metric_stats = stats[metric_key]
                f.write(f"| {metric_key.capitalize()} | {metric_stats['mean']:.3f} | {metric_stats['median']:.3f} | {metric_stats['std']:.3f} | {metric_stats['min']:.3f} | {metric_stats['max']:.3f} |\n")
        
        f.write("\n")
        
        # Per-Query Performance
        f.write("## Per-Query Performance\n\n")
        
        for idx, result in enumerate(evaluation_results['per_query_results'], 1):
            f.write(f"### Query {idx}\n\n")
            f.write(f"**Question**: {result['question']}\n\n")
            
            if "error" in result:
                f.write(f"**Error**: {result['error']}\n\n")
                continue
            
            f.write(f"**Ground Truth Chunks**: `{', '.join(result['ground_truth_chunks'])}`\n\n")
            f.write(f"**Retrieved Chunks** (top 5): `{', '.join(result['retrieved_chunks'][:5])}`\n\n")
            
            # Metrics table
            f.write("| K | Precision@K | Recall@K | F1@K |\n")
            f.write("|---|-------------|----------|------|\n")
            
            for k in k_values:
                metrics = result['metrics']
                precision = metrics.get(f"precision@{k}", 0.0)
                recall = metrics.get(f"recall@{k}", 0.0)
                f1 = metrics.get(f"f1@{k}", 0.0)
                f.write(f"| {k} | {precision:.3f} | {recall:.3f} | {f1:.3f} |\n")
            
            f.write("\n")
    
    print(f"\n✓ Report saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate RAG retrieval quality')
    parser.add_argument('--ground-truth', type=str, 
                        default='reports/rag_evaluation/ibm_rag_ground_truth.json',
                        help='Path to ground truth JSON file')
    parser.add_argument('--namespace', type=str, default=None,
                        help='Pinecone namespace to search (auto-detect if not provided)')
    parser.add_argument('--k', nargs='+', type=int, default=[3, 5, 10, 20],
                        help='K values to evaluate (e.g., --k 3 5 10)')
    parser.add_argument('--limit', type=int, default=None,
                        help='Limit number of questions to evaluate')
    parser.add_argument('--verbose', action='store_true',
                        help='Print detailed results for each query')
    parser.add_argument('--output-dir', type=str, default='reports/rag_evaluation',
                        help='Directory to save results')
    
    args = parser.parse_args()
    
    # Load ground truth
    ground_truth_path = os.path.join(project_root, args.ground_truth)
    ground_truth_data = load_ground_truth(ground_truth_path)
    
    # Determine namespace
    if args.namespace:
        namespace = args.namespace
    else:
        # Auto-detect IBM namespace
        all_namespaces = get_all_namespaces()
        ibm_namespaces = [ns for ns in all_namespaces if 'ibm' in ns.lower()]
        
        if not ibm_namespaces:
            print(f"✗ No IBM namespace found. Available namespaces: {all_namespaces}")
            sys.exit(1)
        
        namespace = ibm_namespaces[0]
        print(f"✓ Auto-detected namespace: {namespace}")
    
    # Run evaluation
    results = evaluate_retrieval(
        ground_truth_data,
        namespace,
        k_values=args.k,
        limit=args.limit,
        verbose=args.verbose
    )
    
    # Save results
    output_dir = os.path.join(project_root, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    # Save JSON
    json_path = os.path.join(output_dir, 'evaluation_results.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f"✓ JSON results saved to: {json_path}")
    
    # Generate markdown report
    report_path = os.path.join(output_dir, 'evaluation_report.md')
    generate_report(results, report_path)
    
    # Print summary
    print(f"\n{'='*80}")
    print("EVALUATION SUMMARY")
    print(f"{'='*80}")
    for k in args.k:
        stats = results['aggregate_statistics']
        print(f"\nK={k}:")
        print(f"  Precision@{k}: {stats[f'precision@{k}']['mean']:.3f} (±{stats[f'precision@{k}']['std']:.3f})")
        print(f"  Recall@{k}: {stats[f'recall@{k}']['mean']:.3f} (±{stats[f'recall@{k}']['std']:.3f})")
        print(f"  F1@{k}: {stats[f'f1@{k}']['mean']:.3f} (±{stats[f'f1@{k}']['std']:.3f})")
    print(f"\n{'='*80}\n")


if __name__ == "__main__":
    main()
