#!/usr/bin/env python3
"""
predict_turning_point.py
Predict turning points using interpretable baselines.

Implements three baseline methods:
1. End baseline: predict the final paragraph(s)
2. Change magnitude baseline: predict max change score
3. Smoothed change-point: smoothed change with peak detection

Evaluation metrics:
- Hit@1: prediction is inside gold span
- Recall@k: any of top-k predictions hits gold span
- MRR: mean reciprocal rank
- Distance error: min distance to gold span

Usage:
    python predict_turning_point.py --features features.csv --annotations annotations.csv
    python predict_turning_point.py --features features.csv --annotations annotations.csv --output results.csv

Author: Arthur F. Ramos
License: MIT
"""

import argparse
import csv
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict
from collections import defaultdict


@dataclass
class GoldAnnotation:
    """Gold standard annotation for a turning point."""
    story_id: str
    paragraph_start: int
    paragraph_end: int
    span_type: str  # primary / secondary
    grace_typed: bool
    grace_outcome: str
    trigger_type: str


@dataclass
class Prediction:
    """A turning point prediction."""
    story_id: str
    method: str
    predicted_index: int
    score: float
    rank: int


@dataclass
class EvaluationResult:
    """Evaluation metrics for a single story."""
    story_id: str
    method: str
    gold_start: int
    gold_end: int
    predicted_index: int
    hit_at_1: int  # 1 if hit, 0 if miss
    recall_at_3: int
    recall_at_5: int
    reciprocal_rank: float
    distance_error: int
    grace_typed: bool


def load_features(csv_path: str) -> Dict[str, List[Dict]]:
    """
    Load features from CSV file.

    Args:
        csv_path: Path to features CSV

    Returns:
        Dictionary mapping story_id to list of feature dicts
    """
    features_by_story = defaultdict(list)

    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            story_id = row['story_id']
            # Convert numeric fields
            for key in row:
                if key != 'story_id':
                    try:
                        row[key] = float(row[key])
                    except ValueError:
                        pass
            features_by_story[story_id].append(row)

    # Sort by paragraph index
    for story_id in features_by_story:
        features_by_story[story_id].sort(key=lambda x: x['paragraph_index'])

    return dict(features_by_story)


def load_annotations(csv_path: str) -> Dict[str, List[GoldAnnotation]]:
    """
    Load gold annotations from CSV file.

    Args:
        csv_path: Path to annotations CSV

    Returns:
        Dictionary mapping story_id to list of GoldAnnotation objects
    """
    annotations_by_story = defaultdict(list)

    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            ann = GoldAnnotation(
                story_id=row['story_id'],
                paragraph_start=int(row['paragraph_start']),
                paragraph_end=int(row['paragraph_end']),
                span_type=row['span_type'],
                grace_typed=row['grace_typed'] == '1',
                grace_outcome=row.get('grace_outcome', 'na'),
                trigger_type=row.get('trigger_type', 'other')
            )
            annotations_by_story[row['story_id']].append(ann)

    return dict(annotations_by_story)


def predict_end_baseline(features: List[Dict], k: int = 1) -> List[Tuple[int, float]]:
    """
    End baseline: predict the last k paragraphs.

    Args:
        features: List of feature dicts for a story
        k: Number of predictions to return

    Returns:
        List of (paragraph_index, score) tuples, sorted by score descending
    """
    n = len(features)
    predictions = []

    for i in range(min(k, n)):
        idx = n - i
        para_idx = int(features[idx - 1]['paragraph_index'])
        score = 1.0 / (i + 1)  # Descending scores
        predictions.append((para_idx, score))

    return predictions


def predict_change_magnitude(features: List[Dict], k: int = 5) -> List[Tuple[int, float]]:
    """
    Change magnitude baseline: predict paragraphs with highest change scores.

    Args:
        features: List of feature dicts for a story
        k: Number of predictions to return

    Returns:
        List of (paragraph_index, score) tuples, sorted by score descending
    """
    scored = []

    for feat in features:
        para_idx = int(feat['paragraph_index'])
        score = float(feat.get('change_magnitude', 0))
        scored.append((para_idx, score))

    # Sort by score descending
    scored.sort(key=lambda x: x[1], reverse=True)

    return scored[:k]


def smooth_signal(values: List[float], window: int = 3) -> List[float]:
    """
    Apply moving average smoothing.

    Args:
        values: List of values to smooth
        window: Smoothing window size

    Returns:
        Smoothed values
    """
    if len(values) <= window:
        return values

    smoothed = []
    half_window = window // 2

    for i in range(len(values)):
        start = max(0, i - half_window)
        end = min(len(values), i + half_window + 1)
        window_values = values[start:end]
        smoothed.append(sum(window_values) / len(window_values))

    return smoothed


def predict_smoothed_change(features: List[Dict],
                            window: int = 3,
                            k: int = 5) -> List[Tuple[int, float]]:
    """
    Smoothed change-point: smooth change scores and find peaks.

    Args:
        features: List of feature dicts for a story
        window: Smoothing window size
        k: Number of predictions to return

    Returns:
        List of (paragraph_index, score) tuples, sorted by score descending
    """
    # Extract change magnitudes
    indices = [int(feat['paragraph_index']) for feat in features]
    changes = [float(feat.get('change_magnitude', 0)) for feat in features]

    # Smooth
    smoothed = smooth_signal(changes, window)

    # Create scored list
    scored = list(zip(indices, smoothed))

    # Sort by smoothed score descending
    scored.sort(key=lambda x: x[1], reverse=True)

    return scored[:k]


def predict_salience_by_removal(features: List[Dict], k: int = 5) -> List[Tuple[int, float]]:
    """
    Salience-by-removal: estimate salience by contribution to coherence.

    This is a simplified version that estimates how much each paragraph
    contributes to overall narrative flow.

    Args:
        features: List of feature dicts for a story
        k: Number of predictions to return

    Returns:
        List of (paragraph_index, score) tuples, sorted by score descending
    """
    n = len(features)
    if n < 3:
        return predict_change_magnitude(features, k)

    salience_scores = []

    for i, feat in enumerate(features):
        para_idx = int(feat['paragraph_index'])

        # Estimate salience as inverse of local coherence contribution
        # A paragraph is salient if removing it would break coherence

        # Use cohesion with neighbors
        cohesion = float(feat.get('cohesion_score', 0))

        # Compute "bridging" score - how much this paragraph connects prev/next
        if i == 0 or i == n - 1:
            bridge_score = cohesion
        else:
            prev_cohesion = float(features[i - 1].get('cohesion_score', 0))
            next_cohesion = float(features[i + 1].get('cohesion_score', 0)) if i + 1 < n else 0

            # If this paragraph has low cohesion with neighbors but neighbors
            # have high cohesion, this paragraph is a turning point
            local_disruption = (prev_cohesion + next_cohesion) / 2 - cohesion
            bridge_score = max(0, local_disruption)

        # Combine with change magnitude
        change = float(feat.get('change_magnitude', 0))

        salience = 0.6 * change + 0.4 * bridge_score
        salience_scores.append((para_idx, salience))

    # Sort by salience descending
    salience_scores.sort(key=lambda x: x[1], reverse=True)

    return salience_scores[:k]


def is_hit(predicted_idx: int, gold_start: int, gold_end: int) -> bool:
    """Check if prediction falls within gold span."""
    return gold_start <= predicted_idx <= gold_end


def is_relaxed_hit(predicted_idx: int, gold_start: int, gold_end: int,
                   tolerance: int = 1) -> bool:
    """Check if prediction is within tolerance of gold span."""
    return (gold_start - tolerance) <= predicted_idx <= (gold_end + tolerance)


def compute_distance(predicted_idx: int, gold_start: int, gold_end: int) -> int:
    """Compute minimum distance from prediction to gold span."""
    if gold_start <= predicted_idx <= gold_end:
        return 0
    return min(abs(predicted_idx - gold_start), abs(predicted_idx - gold_end))


def evaluate_predictions(predictions: List[Tuple[int, float]],
                         gold: GoldAnnotation,
                         method: str) -> EvaluationResult:
    """
    Evaluate predictions against gold annotation.

    Args:
        predictions: List of (index, score) tuples, sorted by score descending
        gold: Gold annotation
        method: Name of prediction method

    Returns:
        EvaluationResult object
    """
    gold_start = gold.paragraph_start
    gold_end = gold.paragraph_end

    # Hit@1
    hit_at_1 = 1 if predictions and is_hit(predictions[0][0], gold_start, gold_end) else 0

    # Recall@3 and Recall@5
    recall_at_3 = 1 if any(is_hit(p[0], gold_start, gold_end) for p in predictions[:3]) else 0
    recall_at_5 = 1 if any(is_hit(p[0], gold_start, gold_end) for p in predictions[:5]) else 0

    # MRR
    reciprocal_rank = 0.0
    for rank, (idx, score) in enumerate(predictions, 1):
        if is_hit(idx, gold_start, gold_end):
            reciprocal_rank = 1.0 / rank
            break

    # Distance error
    distance_error = compute_distance(predictions[0][0], gold_start, gold_end) if predictions else -1

    return EvaluationResult(
        story_id=gold.story_id,
        method=method,
        gold_start=gold_start,
        gold_end=gold_end,
        predicted_index=predictions[0][0] if predictions else -1,
        hit_at_1=hit_at_1,
        recall_at_3=recall_at_3,
        recall_at_5=recall_at_5,
        reciprocal_rank=round(reciprocal_rank, 4),
        distance_error=distance_error,
        grace_typed=gold.grace_typed
    )


def run_evaluation(features_by_story: Dict[str, List[Dict]],
                   annotations_by_story: Dict[str, List[GoldAnnotation]]) -> List[EvaluationResult]:
    """
    Run all prediction methods and evaluate.

    Args:
        features_by_story: Features organized by story
        annotations_by_story: Gold annotations organized by story

    Returns:
        List of EvaluationResult objects
    """
    results = []

    for story_id, annotations in annotations_by_story.items():
        if story_id not in features_by_story:
            print(f"Warning: No features for story {story_id}")
            continue

        features = features_by_story[story_id]

        # Get primary annotation only
        primary_anns = [a for a in annotations if a.span_type == 'primary']
        if not primary_anns:
            print(f"Warning: No primary annotation for story {story_id}")
            continue

        gold = primary_anns[0]

        # Run each method
        methods = {
            'end_baseline': predict_end_baseline(features, k=5),
            'change_magnitude': predict_change_magnitude(features, k=5),
            'smoothed_change': predict_smoothed_change(features, window=3, k=5),
            'salience_removal': predict_salience_by_removal(features, k=5)
        }

        for method_name, predictions in methods.items():
            result = evaluate_predictions(predictions, gold, method_name)
            results.append(result)

    return results


def compute_aggregate_metrics(results: List[EvaluationResult]) -> Dict[str, Dict[str, float]]:
    """
    Compute aggregate metrics per method.

    Args:
        results: List of evaluation results

    Returns:
        Dictionary mapping method -> metric -> value
    """
    metrics_by_method = defaultdict(lambda: defaultdict(list))

    for r in results:
        metrics_by_method[r.method]['hit_at_1'].append(r.hit_at_1)
        metrics_by_method[r.method]['recall_at_3'].append(r.recall_at_3)
        metrics_by_method[r.method]['recall_at_5'].append(r.recall_at_5)
        metrics_by_method[r.method]['mrr'].append(r.reciprocal_rank)
        metrics_by_method[r.method]['distance_error'].append(r.distance_error)

    aggregates = {}
    for method, metrics in metrics_by_method.items():
        aggregates[method] = {
            'hit_at_1': round(sum(metrics['hit_at_1']) / len(metrics['hit_at_1']), 4),
            'recall_at_3': round(sum(metrics['recall_at_3']) / len(metrics['recall_at_3']), 4),
            'recall_at_5': round(sum(metrics['recall_at_5']) / len(metrics['recall_at_5']), 4),
            'mrr': round(sum(metrics['mrr']) / len(metrics['mrr']), 4),
            'mean_distance': round(sum(metrics['distance_error']) / len(metrics['distance_error']), 2),
            'n_stories': len(metrics['hit_at_1'])
        }

    return aggregates


def save_results(results: List[EvaluationResult],
                 aggregates: Dict[str, Dict[str, float]],
                 output_path: str) -> None:
    """
    Save evaluation results to CSV.
    """
    # Per-story results
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'story_id', 'method', 'gold_start', 'gold_end', 'predicted_index',
            'hit_at_1', 'recall_at_3', 'recall_at_5', 'reciprocal_rank',
            'distance_error', 'grace_typed'
        ])
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))

    print(f"Per-story results saved to {output_path}")

    # Aggregate results
    agg_path = output_path.replace('.csv', '_aggregate.csv')
    with open(agg_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'method', 'hit_at_1', 'recall_at_3', 'recall_at_5', 'mrr',
            'mean_distance', 'n_stories'
        ])
        writer.writeheader()
        for method, metrics in aggregates.items():
            row = {'method': method, **metrics}
            writer.writerow(row)

    print(f"Aggregate results saved to {agg_path}")


def print_results_table(aggregates: Dict[str, Dict[str, float]]) -> None:
    """Print results as a formatted table."""
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    print(f"{'Method':<20} {'Hit@1':>8} {'R@3':>8} {'R@5':>8} {'MRR':>8} {'Dist':>8}")
    print("-" * 80)

    for method in ['end_baseline', 'change_magnitude', 'smoothed_change', 'salience_removal']:
        if method in aggregates:
            m = aggregates[method]
            print(f"{method:<20} {m['hit_at_1']:>8.3f} {m['recall_at_3']:>8.3f} "
                  f"{m['recall_at_5']:>8.3f} {m['mrr']:>8.3f} {m['mean_distance']:>8.1f}")

    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="Predict turning points and evaluate against gold annotations"
    )

    parser.add_argument(
        '--features', '-f',
        required=True,
        help='Path to features CSV file'
    )
    parser.add_argument(
        '--annotations', '-a',
        required=True,
        help='Path to annotations CSV file'
    )
    parser.add_argument(
        '--output', '-o',
        default='results.csv',
        help='Output path for results CSV (default: results.csv)'
    )

    args = parser.parse_args()

    # Load data
    print("Loading features...")
    features_by_story = load_features(args.features)
    print(f"  Loaded features for {len(features_by_story)} stories")

    print("Loading annotations...")
    annotations_by_story = load_annotations(args.annotations)
    print(f"  Loaded annotations for {len(annotations_by_story)} stories")

    # Run evaluation
    print("\nRunning evaluation...")
    results = run_evaluation(features_by_story, annotations_by_story)

    # Compute aggregates
    aggregates = compute_aggregate_metrics(results)

    # Output
    print_results_table(aggregates)
    save_results(results, aggregates, args.output)

    return 0


if __name__ == '__main__':
    exit(main())
