"""
EC Evaluation Module for BioPathNet

This module provides an adapter to convert BioPathNet outputs to EC format
and implements the EC evaluation metrics for drug repurposing.

"""

import torch
import numpy as np
import polars as pl
from typing import List, Dict, Tuple, Optional, Union
from sklearn.metrics import precision_recall_curve, f1_score, auc, roc_auc_score


class ECMetrics:
    """
    Implementation of EC evaluation metrics.
    
    This class provides methods to compute:
    - Full-matrix ranking: Recall@n, AUROC
    - Disease-specific ranking: Hit@k, MRR
    - Classification: Accuracy, F1 Score, AUPRC
    
    Supports optional relation filtering to compute metrics for specific relations only.
    """
    
    def __init__(self):
        """Initialize the metrics calculator."""
        pass
    
    # ==================== Relation Filtering ====================
    
    def filter_by_relation(
        self,
        matrix: pl.DataFrame,
        relation_filter: Optional[Union[str, List[str]]] = None,
        relation_col: str = "relation"
    ) -> pl.DataFrame:
        """
        Filter the matrix by specific relation type(s).
        
        Args:
            matrix: DataFrame with predictions
            relation_filter: Relation name(s) to filter by. Can be:
                - None: No filtering, use all relations
                - str: Single relation name (e.g., "indication")
                - List[str]: Multiple relation names (e.g., ["indication", "treats"])
            relation_col: Column name containing relation information
            
        Returns:
            Filtered DataFrame (or original if no filter specified)
        """
        if relation_filter is None:
            return matrix
        
        # Check if relation column exists
        if relation_col not in matrix.columns:
            raise ValueError(
                f"Relation column '{relation_col}' not found in DataFrame. "
                f"Available columns: {matrix.columns}"
            )
        
        # Convert single relation to list
        if isinstance(relation_filter, str):
            relation_filter = [relation_filter]
        
        # Filter by relations
        filtered = matrix.filter(pl.col(relation_col).is_in(relation_filter))
        
        if len(filtered) == 0:
            available_relations = matrix.select(pl.col(relation_col).unique()).to_series().to_list()
            raise ValueError(
                f"No data found for relation(s) {relation_filter}. "
                f"Available relations: {available_relations}"
            )
        
        return filtered
    
    def get_available_relations(
        self,
        matrix: pl.DataFrame,
        relation_col: str = "relation"
    ) -> List[str]:
        """
        Get list of unique relations in the DataFrame.
        
        Args:
            matrix: DataFrame with predictions
            relation_col: Column name containing relation information
            
        Returns:
            List of unique relation names
        """
        if relation_col not in matrix.columns:
            return []
        return matrix.select(pl.col(relation_col).unique()).to_series().to_list()
    
    # ==================== Full Matrix Ranking ====================
    
    def recall_at_n(
        self,
        matrix: pl.DataFrame,
        n_list: List[int],
        bool_test_col: str = "is_known_positive",
        score_col: str = "treat score",
        perform_sort: bool = True
    ) -> List[float]:
        """
        Compute Recall@n for a list of n values.
        
        Recall@n = |{(d,i) ∈ GT : rank(d,i) ≤ n}| / |GT|
        
        Args:
            matrix: DataFrame with drug-disease pairs and scores
            n_list: List of n values to compute Recall@n for
            bool_test_col: Column name for known positive test pairs
            score_col: Column name for prediction scores
            perform_sort: Whether to sort by score
            
        Returns:
            List of Recall@n scores
        """
        # Number of known positives
        N = len(matrix.filter(pl.col(bool_test_col)))
        if N == 0:
            return [0.0] * len(n_list)
        
        # Sort by score
        if perform_sort:
            matrix = matrix.sort(by=score_col, descending=True)
        
        # Get ranks of known positives (1-indexed)
        ranks_series = (
            matrix.with_row_index("index")
            .filter(pl.col(bool_test_col))
            .select(pl.col("index"))
            .to_series() + 1
        )
        
        # Recall@n = proportion of positives with rank <= n
        recall_list = [(ranks_series <= n).sum() / N for n in n_list]
        return recall_list
    
    def auroc_full_matrix(
        self,
        matrix: pl.DataFrame,
        bool_test_col_pos: str = "is_known_positive",
        bool_test_col_neg: str = "is_known_negative",
        score_col: str = "treat score"
    ) -> float:
        """
        Compute AUROC for full matrix ranking.
        
        Args:
            matrix: DataFrame with drug-disease pairs
            bool_test_col_pos: Column for positive test pairs
            bool_test_col_neg: Column for negative test pairs (optional)
            score_col: Column for prediction scores
            
        Returns:
            AUROC score
        """
        y_true = matrix.select(pl.col(bool_test_col_pos)).to_series().to_numpy()
        y_score = matrix.select(pl.col(score_col)).to_series().to_numpy()
        
        # Only compute if we have both positives and negatives
        if y_true.sum() == 0 or y_true.sum() == len(y_true):
            return 0.5
        
        return roc_auc_score(y_true, y_score)
    
    # ==================== Disease-Specific Ranking ====================
    
    def hit_at_k(
        self,
        matrix: pl.DataFrame,
        k_max: int,
        bool_test_col: str = "is_known_positive",
        score_col: str = "treat score",
        target_col: str = "target"
    ) -> pl.DataFrame:
        """
        Compute disease-specific Hit@k.
        
        Hit@k measures proportion of positive pairs with disease-specific rank <= k.
        Disease-specific rank = rank of drug among all drugs for that disease.
        
        Args:
            matrix: DataFrame with drug-disease pairs
            k_max: Maximum k value
            bool_test_col: Column for positive test pairs
            score_col: Column for prediction scores
            target_col: Column for disease/target identifier
            
        Returns:
            DataFrame with k values and Hit@k scores
        """
        # Restrict to diseases with known positives (test diseases)
        test_diseases = (
            matrix.group_by(target_col)
            .agg(pl.col(bool_test_col).sum().alias("num_known_positives"))
            .filter(pl.col("num_known_positives") > 0)
            .select(pl.col(target_col))
            .to_series()
            .to_list()
        )
        matrix = matrix.filter(pl.col(target_col).is_in(test_diseases))
        
        # Add disease-specific ranks (rank within each disease)
        matrix = matrix.with_columns(
            disease_rank=pl.col(score_col).rank(descending=True, method="random").over(target_col)
        )
        
        # For positives, compute rank among positives for filtered ranking
        positive_matrix = matrix.filter(pl.col(bool_test_col)).with_columns(
            disease_rank_among_positives=pl.col(score_col).rank(descending=True, method="dense").over(target_col)
        )
        
        # Compute rank against negatives only (filtered ranking)
        positive_matrix = positive_matrix.with_columns(
            disease_rank_against_negatives=(
                pl.col("disease_rank").cast(pl.Int64) - 
                pl.col("disease_rank_among_positives").cast(pl.Int64) + 1
            ).cast(pl.UInt64)
        )
        
        # Count positives at each rank
        N_positives = len(positive_matrix)
        if N_positives == 0:
            return pl.DataFrame({"k": list(range(1, k_max + 1)), "hit_at_k": [0.0] * k_max})
        
        ranks_count = (
            positive_matrix.group_by("disease_rank_against_negatives")
            .len()
            .sort("disease_rank_against_negatives")
            .with_columns(pl.col("len").cum_sum().alias("cumulative_len"))
        )
        
        # Compute Hit@k
        hit_at_k_dict = {}
        for k in range(1, k_max + 1):
            hits = ranks_count.filter(
                pl.col("disease_rank_against_negatives") <= k
            ).select(pl.col("cumulative_len").max())
            
            if hits.height > 0 and hits[0, 0] is not None:
                hit_at_k_dict[k] = hits[0, 0] / N_positives
            else:
                hit_at_k_dict[k] = 0.0
        
        return pl.DataFrame({
            "k": list(hit_at_k_dict.keys()),
            "hit_at_k": list(hit_at_k_dict.values())
        })
    
    def disease_specific_mrr(
        self,
        matrix: pl.DataFrame,
        bool_test_col: str = "is_known_positive",
        score_col: str = "treat score",
        target_col: str = "target"
    ) -> float:
        """
        Compute disease-specific Mean Reciprocal Rank.
        
        MRR = (1/|GT|) × Σ 1/rank_i(d)
        
        where rank_i(d) is the disease-specific rank of drug d for disease i.
        
        Args:
            matrix: DataFrame with drug-disease pairs
            bool_test_col: Column for positive test pairs
            score_col: Column for prediction scores
            target_col: Column for disease identifier
            
        Returns:
            MRR score
        """
        # Restrict to test diseases
        test_diseases = (
            matrix.group_by(target_col)
            .agg(pl.col(bool_test_col).sum().alias("num_known_positives"))
            .filter(pl.col("num_known_positives") > 0)
            .select(pl.col(target_col))
            .to_series()
            .to_list()
        )
        matrix = matrix.filter(pl.col(target_col).is_in(test_diseases))
        
        # Add disease-specific ranks
        matrix = matrix.with_columns(
            disease_rank=pl.col(score_col).rank(descending=True, method="random").over(target_col)
        )
        
        # Get positive samples
        positive_matrix = matrix.filter(pl.col(bool_test_col)).with_columns(
            disease_rank_among_positives=pl.col(score_col).rank(descending=True, method="dense").over(target_col)
        )
        
        # Filtered ranking
        positive_matrix = positive_matrix.with_columns(
            disease_rank_against_negatives=(
                pl.col("disease_rank").cast(pl.Int64) - 
                pl.col("disease_rank_among_positives").cast(pl.Int64) + 1
            ).cast(pl.UInt64)
        )
        
        # MRR = mean(1/rank)
        mrr = (1 / positive_matrix["disease_rank_against_negatives"]).mean()
        return mrr if mrr is not None else 0.0
    
    # ==================== Classification Metrics ====================
    
    def f1_score(
        self,
        matrix: pl.DataFrame,
        bool_test_col_pos: str = "is_known_positive",
        bool_test_col_neg: str = "is_known_negative",
        score_col: str = "treat score",
        threshold: float = 0.5
    ) -> float:
        """
        Compute F1 score using binary classification.
        
        Args:
            matrix: DataFrame with drug-disease pairs
            bool_test_col_pos: Column for positive test pairs
            bool_test_col_neg: Column for negative test pairs
            score_col: Column for prediction scores
            threshold: Classification threshold (default 0.5)
            
        Returns:
            F1 score
        """
        ground_truth = matrix.filter(
            pl.col(bool_test_col_pos) | pl.col(bool_test_col_neg)
        )
        y_true = ground_truth.select(pl.col(bool_test_col_pos)).to_series().to_numpy()
        y_score = ground_truth.select(pl.col(score_col)).to_series().to_numpy()
        
        y_pred = (y_score > threshold).astype(int)
        return f1_score(y_true, y_pred)
    
    def accuracy(
        self,
        matrix: pl.DataFrame,
        bool_test_col_pos: str = "is_known_positive",
        bool_test_col_neg: str = "is_known_negative",
        score_col: str = "treat score",
        threshold: float = 0.5
    ) -> float:
        """
        Compute classification accuracy.
        
        Args:
            matrix: DataFrame with drug-disease pairs
            bool_test_col_pos: Column for positive test pairs
            bool_test_col_neg: Column for negative test pairs
            score_col: Column for prediction scores
            threshold: Classification threshold
            
        Returns:
            Accuracy score
        """
        ground_truth = matrix.filter(
            pl.col(bool_test_col_pos) | pl.col(bool_test_col_neg)
        )
        y_true = ground_truth.select(pl.col(bool_test_col_pos)).to_series().to_numpy()
        y_score = ground_truth.select(pl.col(score_col)).to_series().to_numpy()
        
        y_pred = (y_score > threshold).astype(int)
        return (y_true == y_pred).mean()
    
    def auprc(
        self,
        matrix: pl.DataFrame,
        bool_test_col_pos: str = "is_known_positive",
        bool_test_col_neg: str = "is_known_negative",
        score_col: str = "treat score"
    ) -> float:
        """
        Compute Area Under Precision-Recall Curve.
        
        Args:
            matrix: DataFrame with drug-disease pairs
            bool_test_col_pos: Column for positive test pairs
            bool_test_col_neg: Column for negative test pairs
            score_col: Column for prediction scores
            
        Returns:
            AUPRC score
        """
        ground_truth = matrix.filter(
            pl.col(bool_test_col_pos) | pl.col(bool_test_col_neg)
        )
        y_true = ground_truth.select(pl.col(bool_test_col_pos)).to_series().to_numpy()
        y_score = ground_truth.select(pl.col(score_col)).to_series().to_numpy()
        
        if y_true.sum() == 0 or y_true.sum() == len(y_true):
            return 0.0
        
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        return auc(recall, precision)
    
    # ==================== Compute All Metrics ====================
    
    def compute_all_metrics(
        self,
        matrix: pl.DataFrame,
        n_list: List[int] = [100, 500, 1000, 5000, 10000],
        k_max: int = 100,
        bool_test_col_pos: str = "is_known_positive",
        bool_test_col_neg: str = "is_known_negative",
        score_col: str = "treat score",
        target_col: str = "target",
        relation_filter: Optional[Union[str, List[str]]] = None,
        relation_col: str = "relation"
    ) -> Dict[str, Union[float, List[float], Dict]]:
        """
        Compute all EC metrics.
        
        Args:
            matrix: DataFrame with drug-disease pairs
            n_list: List of n values for Recall@n
            k_max: Maximum k for Hit@k
            bool_test_col_pos: Column for positive test pairs
            bool_test_col_neg: Column for negative test pairs
            score_col: Column for prediction scores
            target_col: Column for disease identifier
            relation_filter: Optional relation(s) to filter by. Can be:
                - None: Use all relations (default)
                - str: Single relation name (e.g., "indication")
                - List[str]: Multiple relation names
            relation_col: Column name containing relation information
            
        Returns:
            Dictionary with all computed metrics
        """
        # Apply relation filter if specified
        if relation_filter is not None:
            matrix = self.filter_by_relation(matrix, relation_filter, relation_col)
        
        results = {}
        
        # Store filter info in results
        if relation_filter is not None:
            if isinstance(relation_filter, str):
                results['_relation_filter'] = relation_filter
            else:
                results['_relation_filter'] = ','.join(relation_filter)
        
        # Full-matrix ranking metrics
        recall_scores = self.recall_at_n(
            matrix, n_list, bool_test_col_pos, score_col
        )
        for n, score in zip(n_list, recall_scores):
            results[f'recall@{n}'] = score
        
        # AUROC (only if we have negatives)
        has_negatives = matrix.select(pl.col(bool_test_col_neg).sum()).item() > 0
        
        if has_negatives:
            results['auroc'] = self.auroc_full_matrix(
                matrix, bool_test_col_pos, bool_test_col_neg, score_col
            )
        
        # Disease-specific ranking metrics
        hit_at_k_df = self.hit_at_k(
            matrix, k_max, bool_test_col_pos, score_col, target_col
        )
        
        for row in hit_at_k_df.iter_rows(named=True):
            results[f'hit@{row["k"]}'] = row['hit_at_k']
        
        results['mrr'] = self.disease_specific_mrr(
            matrix, bool_test_col_pos, score_col, target_col
        )
        
        # Classification metrics (only if we have negatives)
        if has_negatives:
            results['f1'] = self.f1_score(
                matrix, bool_test_col_pos, bool_test_col_neg, score_col
            )
            results['accuracy'] = self.accuracy(
                matrix, bool_test_col_pos, bool_test_col_neg, score_col
            )
            results['auprc'] = self.auprc(
                matrix, bool_test_col_pos, bool_test_col_neg, score_col
            )
        
        return results
    
    def compute_metrics_per_relation(
        self,
        matrix: pl.DataFrame,
        n_list: List[int] = [100, 500, 1000, 5000, 10000],
        k_max: int = 100,
        bool_test_col_pos: str = "is_known_positive",
        bool_test_col_neg: str = "is_known_negative",
        score_col: str = "treat score",
        target_col: str = "target",
        relation_col: str = "relation"
    ) -> Dict[str, Dict[str, Union[float, List[float]]]]:
        """
        Compute metrics separately for each relation type.
        
        Args:
            matrix: DataFrame with drug-disease pairs
            n_list: List of n values for Recall@n
            k_max: Maximum k for Hit@k
            bool_test_col_pos: Column for positive test pairs
            bool_test_col_neg: Column for negative test pairs
            score_col: Column for prediction scores
            target_col: Column for disease identifier
            relation_col: Column name containing relation information
            
        Returns:
            Dictionary mapping relation names to their metric results
        """
        relations = self.get_available_relations(matrix, relation_col)
        
        if not relations:
            # No relation column, compute metrics for all data
            return {"all": self.compute_all_metrics(
                matrix, n_list, k_max, bool_test_col_pos, 
                bool_test_col_neg, score_col, target_col
            )}
        
        results = {}
        
        # Compute metrics for each relation
        for relation in relations:
            try:
                results[relation] = self.compute_all_metrics(
                    matrix, n_list, k_max, bool_test_col_pos, bool_test_col_neg,
                    score_col, target_col, relation_filter=relation, relation_col=relation_col
                )
            except ValueError as e:
                # Skip relations with no data
                print(f"Warning: Skipping relation '{relation}': {e}")
                continue
        
        # Also compute overall metrics (all relations)
        results["_all_relations"] = self.compute_all_metrics(
            matrix, n_list, k_max, bool_test_col_pos, 
            bool_test_col_neg, score_col, target_col
        )
        
        return results
    
    def print_metrics_report(
        self, 
        results: Dict[str, float], 
        title: str = "EC Evaluation Results",
        relation_filter: Optional[str] = None
    ):
        """
        Print a formatted report of the metrics.
        
        Args:
            results: Dictionary of metric results
            title: Report title
            relation_filter: Optional relation filter info to display
        """
        print("=" * 60)
        print(f" {title}")
        if relation_filter:
            print(f" Relation Filter: {relation_filter}")
        elif '_relation_filter' in results:
            print(f" Relation Filter: {results['_relation_filter']}")
        print("=" * 60)
        
        # Group metrics (exclude internal keys starting with _)
        recall_metrics = {k: v for k, v in results.items() 
                        if k.startswith('recall@') and not k.startswith('_')}
        hit_metrics = {k: v for k, v in results.items() 
                      if k.startswith('hit@') and not k.startswith('_')}
        other_metrics = {k: v for k, v in results.items() 
                        if not k.startswith('recall@') and not k.startswith('hit@') 
                        and not k.startswith('_')}
        
        if recall_metrics:
            print("\n📊 Full-Matrix Ranking (Recall@n):")
            for k, v in sorted(recall_metrics.items(), key=lambda x: int(x[0].split('@')[1])):
                print(f"  {k}: {v:.4f}")
        
        if hit_metrics:
            print("\n🎯 Disease-Specific Ranking (Hit@k):")
            for k, v in sorted(hit_metrics.items(), key=lambda x: int(x[0].split('@')[1])):
                print(f"  {k}: {v:.4f}")
        
        if other_metrics:
            print("\n📈 Other Metrics:")
            for k, v in sorted(other_metrics.items()):
                if isinstance(v, float):
                    print(f"  {k.upper()}: {v:.4f}")
        
        print("=" * 60)
    
    def print_per_relation_report(
        self, 
        results: Dict[str, Dict[str, float]],
        title: str = "EC Evaluation Results (Per Relation)"
    ):
        """
        Print a formatted report of metrics per relation.
        
        Args:
            results: Dictionary mapping relation names to metric results
            title: Report title
        """
        print("=" * 70)
        print(f" {title}")
        print("=" * 70)
        
        for relation, metrics in results.items():
            if relation.startswith('_'):
                relation_display = "All Relations (Combined)"
            else:
                relation_display = relation
            
            print(f"\n{'─' * 60}")
            print(f" Relation: {relation_display}")
            print(f"{'─' * 60}")
            
            # Show key metrics only for brevity
            key_metrics = ['mrr', 'hit@1', 'hit@10', 'recall@100', 'recall@1000', 'auroc']
            for k in key_metrics:
                if k in metrics:
                    print(f"  {k}: {metrics[k]:.4f}")
        
        print("\n" + "=" * 70)
