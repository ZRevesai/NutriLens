"""
Interpretability Evaluation Metrics

Implements the seven specialized metrics from Section 3.3.2:
- Nutrition Feature Precision (Equation 14)
- Attribution Accuracy (Equation 15)
- Explanation Accuracy (Equation 16)
- Computation Overhead (Equation 17)
- Stability Coefficient (Equation 18)
- Resource Usage Classification
- Processing Time Efficiency
"""

import torch
import numpy as np
import time
from typing import Dict, List, Tuple, Optional
from scipy.stats import pearsonr


class InterpretabilityMetrics:
    """
    Evaluates interpretability quality of NutriLens explanations.

    Implements all metrics from Section 3.3.2 of the paper.
    """

    def __init__(self):
        self.metrics = {}

    def nutrition_feature_precision(
        self,
        identified_features: List[int],
        correct_features: List[int]
    ) -> float:
        """
        Nutrition Feature Precision (Equation 14).

        NutritionPrecision = (CorrectNutritionalFeatures / TotalIdentifiedFeatures) × 100

        Args:
            identified_features: Features highlighted by attention
            correct_features: Ground truth nutritionally relevant features

        Returns:
            Precision percentage
        """
        if len(identified_features) == 0:
            return 0.0

        correct_identified = len(set(identified_features) & set(correct_features))
        precision = (correct_identified / len(identified_features)) * 100

        return precision

    def attribution_accuracy(
        self,
        attention_weights: np.ndarray,
        expert_rankings: np.ndarray
    ) -> float:
        """
        Attribution Accuracy (Equation 15).

        AttributionAccuracy = (1/N) × Σ Corr(A_i, E_i)

        Args:
            attention_weights: Model attention weights (N, features)
            expert_rankings: Expert importance rankings (N, features)

        Returns:
            Average correlation coefficient
        """
        if attention_weights.shape != expert_rankings.shape:
            raise ValueError("Attention weights and expert rankings must have same shape")

        n_samples = attention_weights.shape[0]
        correlations = []

        for i in range(n_samples):
            if np.std(attention_weights[i]) > 0 and np.std(expert_rankings[i]) > 0:
                corr, _ = pearsonr(attention_weights[i], expert_rankings[i])
                correlations.append(corr)

        return np.mean(correlations) if correlations else 0.0

    def explanation_accuracy(
        self,
        generated_explanations: List[str],
        ground_truth_explanations: List[str]
    ) -> float:
        """
        Explanation Accuracy (Equation 16).

        ExplanationAccuracy = (CorrectExplanations / TotalExplanations) × 100

        Args:
            generated_explanations: Generated textual explanations
            ground_truth_explanations: Clinical ground truth explanations

        Returns:
            Accuracy percentage
        """
        if len(generated_explanations) == 0:
            return 0.0

        correct = sum(
            1 for gen, gt in zip(generated_explanations, ground_truth_explanations)
            if self._compare_explanations(gen, gt)
        )

        return (correct / len(generated_explanations)) * 100

    def _compare_explanations(self, gen: str, gt: str) -> bool:
        """
        Compare generated and ground truth explanations.

        Uses simple keyword matching. In practice, this could use
        more sophisticated NLP metrics like BLEU or BERTScore.

        Args:
            gen: Generated explanation
            gt: Ground truth explanation

        Returns:
            Whether explanations match
        """
        # Simple keyword-based matching
        gen_keywords = set(gen.lower().split())
        gt_keywords = set(gt.lower().split())

        # Jaccard similarity
        intersection = len(gen_keywords & gt_keywords)
        union = len(gen_keywords | gt_keywords)

        return (intersection / union) > 0.5 if union > 0 else False

    def computation_overhead(
        self,
        base_inference_time: float,
        interpretability_time: float
    ) -> float:
        """
        Computation Overhead (Equation 17).

        ComputationOverhead = ((T_interpret - T_base) / T_base) × 100

        Args:
            base_inference_time: Inference time without interpretability (ms)
            interpretability_time: Total time with interpretability (ms)

        Returns:
            Overhead percentage
        """
        if base_inference_time <= 0:
            return 0.0

        overhead = ((interpretability_time - base_inference_time) / base_inference_time) * 100
        return max(0.0, overhead)

    def stability_coefficient(
        self,
        attention_maps: List[np.ndarray],
        reference_attention: np.ndarray
    ) -> float:
        """
        Stability Coefficient (Equation 18).

        StabilityCoefficient = (1/K) × Σ Corr(Att_j, Att_ref)

        Args:
            attention_maps: Attention maps for similar items (K, ...)
            reference_attention: Reference attention pattern

        Returns:
            Average correlation coefficient
        """
        if len(attention_maps) == 0:
            return 0.0

        correlations = []

        for attn_map in attention_maps:
            # Flatten both
            flat_attn = attn_map.flatten()
            flat_ref = reference_attention.flatten()

            # Ensure same size
            min_size = min(len(flat_attn), len(flat_ref))
            flat_attn = flat_attn[:min_size]
            flat_ref = flat_ref[:min_size]

            if np.std(flat_attn) > 0 and np.std(flat_ref) > 0:
                corr, _ = pearsonr(flat_attn, flat_ref)
                correlations.append(corr)

        return np.mean(correlations) if correlations else 0.0

    def resource_usage_classification(
        self,
        memory_usage_kb: float
    ) -> str:
        """
        Resource Usage Classification.

        Classifies memory requirements:
        - Low: < 50 KB (mobile devices)
        - Medium: 50-150 KB (standard computing)
        - High: > 150 KB (dedicated hardware)

        Args:
            memory_usage_kb: Memory allocation in KB

        Returns:
            Classification string
        """
        if memory_usage_kb < 50:
            return "Low"
        elif memory_usage_kb <= 150:
            return "Medium"
        else:
            return "High"

    def processing_time_efficiency(
        self,
        processing_time_ms: float
    ) -> str:
        """
        Processing Time Efficiency.

        Classifies explanation generation speed:
        - Rapid: < 10 ms (immediate feedback)
        - Standard: 10-20 ms (acceptable workflow)
        - Extended: > 20 ms (requires adaptation)

        Args:
            processing_time_ms: Processing time in milliseconds

        Returns:
            Efficiency classification
        """
        if processing_time_ms < 10:
            return "Rapid"
        elif processing_time_ms <= 20:
            return "Standard"
        else:
            return "Extended"

    def compute_all_metrics(
        self,
        predictions: Dict,
        ground_truth: Dict,
        attention_maps: Dict[str, np.ndarray],
        timings: Dict[str, float],
        memory_usage_kb: float
    ) -> Dict[str, any]:
        """
        Compute all interpretability metrics.

        Args:
            predictions: Model predictions with explanations
            ground_truth: Ground truth data
            attention_maps: Attention maps from model
            timings: Timing measurements
            memory_usage_kb: Memory usage in KB

        Returns:
            Dictionary of all metrics
        """
        metrics = {}

        # Nutrition Feature Precision
        if 'identified_features' in predictions and 'correct_features' in ground_truth:
            metrics['nutrition_precision'] = self.nutrition_feature_precision(
                predictions['identified_features'],
                ground_truth['correct_features']
            )

        # Attribution Accuracy
        if 'attention_weights' in predictions and 'expert_rankings' in ground_truth:
            metrics['attribution_accuracy'] = self.attribution_accuracy(
                predictions['attention_weights'],
                ground_truth['expert_rankings']
            )

        # Explanation Accuracy
        if 'explanations' in predictions and 'explanations' in ground_truth:
            metrics['explanation_accuracy'] = self.explanation_accuracy(
                predictions['explanations'],
                ground_truth['explanations']
            )

        # Computation Overhead
        if 'base_time' in timings and 'interpret_time' in timings:
            metrics['computation_overhead'] = self.computation_overhead(
                timings['base_time'],
                timings['interpret_time']
            )

        # Stability Coefficient
        if 'similar_attentions' in attention_maps and 'reference' in attention_maps:
            metrics['stability_coefficient'] = self.stability_coefficient(
                attention_maps['similar_attentions'],
                attention_maps['reference']
            )

        # Resource Usage
        metrics['resource_usage'] = self.resource_usage_classification(
            memory_usage_kb
        )

        # Processing Time Efficiency
        if 'interpret_time' in timings:
            metrics['processing_efficiency'] = self.processing_time_efficiency(
                timings['interpret_time']
            )

        return metrics

    def benchmark_interpretability(
        self,
        model,
        test_loader,
        device='cpu',
        num_samples=100
    ) -> Dict[str, float]:
        """
        Comprehensive interpretability benchmark.

        Args:
            model: NutriLens model
            test_loader: Test data loader
            device: Computing device
            num_samples: Number of samples to evaluate

        Returns:
            Benchmark results
        """
        model.eval()
        results = {
            'base_times': [],
            'interpret_times': [],
            'memory_usage': []
        }

        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                if i >= num_samples:
                    break

                images = batch['images'].to(device)
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                demographic = batch['demographic'].to(device)

                # Base inference time
                start = time.time()
                _ = model(
                    images=images,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    demographic=demographic,
                    return_interpretability=False
                )
                base_time = (time.time() - start) * 1000  # Convert to ms
                results['base_times'].append(base_time)

                # With interpretability
                start = time.time()
                _ = model(
                    images=images,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    demographic=demographic,
                    return_interpretability=True
                )
                interpret_time = (time.time() - start) * 1000
                results['interpret_times'].append(interpret_time)

        # Compute statistics
        benchmark = {
            'avg_base_time_ms': np.mean(results['base_times']),
            'avg_interpret_time_ms': np.mean(results['interpret_times']),
            'avg_overhead_pct': self.computation_overhead(
                np.mean(results['base_times']),
                np.mean(results['interpret_times'])
            ),
            'std_base_time_ms': np.std(results['base_times']),
            'std_interpret_time_ms': np.std(results['interpret_times'])
        }

        return benchmark
