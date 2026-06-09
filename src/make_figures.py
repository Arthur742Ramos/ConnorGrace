#!/usr/bin/env python3
"""
make_figures.py
Generate visualizations for the DHQ paper on grace as turning point.

Figures generated:
1. Story timeline with gold span and model prediction
2. Change score over paragraph index with annotated peaks
3. Feature heatmaps for selected stories
4. Evaluation metrics comparison chart

Usage:
    python make_figures.py --features features.csv --annotations annotations.csv --output_dir figures/
    python make_figures.py --features features.csv --annotations annotations.csv --story goodman

Author: Arthur F. Ramos
License: MIT
"""

import argparse
import csv
import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

# Check for matplotlib availability
try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.colors import LinearSegmentedColormap
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Warning: matplotlib not available. Install with: pip install matplotlib")

# Check for numpy availability
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    print("Warning: numpy not available. Install with: pip install numpy")


# Color scheme for figures (accessible, grayscale-friendly)
COLORS = {
    'gold_span': '#2ecc71',      # Green
    'prediction': '#e74c3c',     # Red
    'change_score': '#3498db',   # Blue
    'cohesion': '#9b59b6',       # Purple
    'dialogue': '#f39c12',       # Orange
    'neutral': '#95a5a6',        # Gray
    'background': '#ecf0f1'      # Light gray
}


def load_features(csv_path: str) -> Dict[str, List[Dict]]:
    """Load features from CSV file."""
    features_by_story = defaultdict(list)

    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            story_id = row['story_id']
            for key in row:
                if key != 'story_id':
                    try:
                        row[key] = float(row[key])
                    except ValueError:
                        pass
            features_by_story[story_id].append(row)

    for story_id in features_by_story:
        features_by_story[story_id].sort(key=lambda x: x['paragraph_index'])

    return dict(features_by_story)


def load_annotations(csv_path: str) -> Dict[str, List[Dict]]:
    """Load annotations from CSV file."""
    annotations_by_story = defaultdict(list)

    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            story_id = row['story_id']
            row['paragraph_start'] = int(row['paragraph_start'])
            row['paragraph_end'] = int(row['paragraph_end'])
            row['grace_typed'] = row['grace_typed'] == '1'
            annotations_by_story[story_id].append(row)

    return dict(annotations_by_story)


def load_results(csv_path: str) -> Dict[str, Dict[str, Dict]]:
    """Load evaluation results from CSV file."""
    results = defaultdict(dict)

    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            story_id = row['story_id']
            method = row['method']
            results[story_id][method] = {
                'predicted_index': int(row['predicted_index']),
                'hit_at_1': int(row['hit_at_1']),
                'distance_error': int(row['distance_error'])
            }

    return dict(results)


def figure_story_timeline(features: List[Dict],
                          annotations: List[Dict],
                          predictions: Dict[str, Dict],
                          story_id: str,
                          output_path: str) -> None:
    """
    Generate Figure 1: Story timeline with gold span and predictions.

    Shows paragraph indices on x-axis, marks gold turning point span,
    and shows predictions from different methods.
    """
    if not HAS_MATPLOTLIB:
        print("Skipping figure: matplotlib not available")
        return

    n_paragraphs = len(features)
    indices = [int(f['paragraph_index']) for f in features]

    # Get primary annotation
    primary = [a for a in annotations if a['span_type'] == 'primary']
    if not primary:
        print(f"No primary annotation for {story_id}")
        return
    gold = primary[0]

    fig, ax = plt.subplots(figsize=(12, 4))

    # Draw timeline
    ax.hlines(0, 1, n_paragraphs, colors=COLORS['neutral'], linewidths=2)

    # Mark all paragraphs
    ax.scatter(indices, [0] * len(indices), c=COLORS['neutral'],
               s=30, zorder=2, alpha=0.5)

    # Highlight gold span
    gold_start = gold['paragraph_start']
    gold_end = gold['paragraph_end']
    ax.axvspan(gold_start - 0.5, gold_end + 0.5, alpha=0.3,
               color=COLORS['gold_span'], label='Gold TP span')

    # Mark gold span paragraphs
    gold_indices = list(range(gold_start, gold_end + 1))
    ax.scatter(gold_indices, [0] * len(gold_indices), c=COLORS['gold_span'],
               s=100, zorder=3, marker='s')

    # Add predictions
    method_offsets = {
        'change_magnitude': 0.15,
        'smoothed_change': 0.30,
        'salience_removal': 0.45
    }
    method_markers = {
        'change_magnitude': '^',
        'smoothed_change': 'o',
        'salience_removal': 'd'
    }
    method_labels = {
        'change_magnitude': 'Change Magnitude',
        'smoothed_change': 'Smoothed Change',
        'salience_removal': 'Salience-by-Removal'
    }

    for method, pred in predictions.items():
        if method == 'end_baseline':
            continue  # Skip trivial baseline in visualization

        pred_idx = pred['predicted_index']
        offset = method_offsets.get(method, 0.2)
        marker = method_markers.get(method, 'o')
        label = method_labels.get(method, method)

        hit = pred.get('hit_at_1', 0)
        color = COLORS['gold_span'] if hit else COLORS['prediction']

        ax.scatter([pred_idx], [offset], c=color, s=150, marker=marker,
                   zorder=4, label=f'{label} ({"hit" if hit else "miss"})')

    # Formatting
    ax.set_xlim(0, n_paragraphs + 1)
    ax.set_ylim(-0.2, 0.6)
    ax.set_xlabel('Paragraph Index', fontsize=12)
    ax.set_title(f'Turning Point Detection: {story_id}', fontsize=14)
    ax.set_yticks([])
    ax.legend(loc='upper left', fontsize=10)

    # Add story length annotation
    ax.annotate(f'n={n_paragraphs}', xy=(n_paragraphs, -0.1),
                fontsize=10, ha='right')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved timeline figure to {output_path}")


def figure_change_scores(features: List[Dict],
                         annotations: List[Dict],
                         story_id: str,
                         output_path: str) -> None:
    """
    Generate Figure 2: Change score over paragraph index.

    Shows change magnitude with annotated gold span.
    """
    if not HAS_MATPLOTLIB:
        print("Skipping figure: matplotlib not available")
        return

    indices = [int(f['paragraph_index']) for f in features]
    changes = [float(f.get('change_magnitude', 0)) for f in features]

    # Get primary annotation
    primary = [a for a in annotations if a['span_type'] == 'primary']
    gold = primary[0] if primary else None

    fig, ax = plt.subplots(figsize=(12, 5))

    # Plot change scores
    ax.plot(indices, changes, color=COLORS['change_score'], linewidth=2,
            marker='o', markersize=4, label='Change Magnitude')

    # Highlight gold span
    if gold:
        ax.axvspan(gold['paragraph_start'] - 0.5, gold['paragraph_end'] + 0.5,
                   alpha=0.2, color=COLORS['gold_span'], label='Gold TP span')

    # Mark peak
    if changes:
        max_idx = indices[changes.index(max(changes))]
        max_val = max(changes)
        ax.scatter([max_idx], [max_val], c=COLORS['prediction'], s=200,
                   marker='*', zorder=5, label=f'Peak (para {max_idx})')
        ax.annotate(f'Peak: {max_val:.2f}', xy=(max_idx, max_val),
                    xytext=(max_idx + 2, max_val + 0.1),
                    fontsize=10, arrowprops=dict(arrowstyle='->', color='gray'))

    # Formatting
    ax.set_xlabel('Paragraph Index', fontsize=12)
    ax.set_ylabel('Change Magnitude (z-score)', fontsize=12)
    ax.set_title(f'Change Score Profile: {story_id}', fontsize=14)
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved change score figure to {output_path}")


def figure_feature_heatmap(features: List[Dict],
                           annotations: List[Dict],
                           story_id: str,
                           output_path: str) -> None:
    """
    Generate Figure 3: Feature heatmap for a story.

    Shows multiple features across paragraphs as a heatmap.
    """
    if not HAS_MATPLOTLIB or not HAS_NUMPY:
        print("Skipping figure: matplotlib/numpy not available")
        return

    # Select features to display
    feature_names = [
        'cohesion_score', 'dialogue_ratio', 'sentiment_score',
        'modal_density', 'negation_density', 'change_magnitude'
    ]
    display_names = [
        'Cohesion', 'Dialogue', 'Sentiment',
        'Modality', 'Negation', 'Change'
    ]

    indices = [int(f['paragraph_index']) for f in features]
    n_para = len(features)
    n_feat = len(feature_names)

    # Build matrix
    matrix = np.zeros((n_feat, n_para))
    for i, fname in enumerate(feature_names):
        values = [float(f.get(fname, 0)) for f in features]
        # Normalize to [0, 1]
        min_v, max_v = min(values), max(values)
        if max_v > min_v:
            values = [(v - min_v) / (max_v - min_v) for v in values]
        else:
            values = [0.5] * len(values)
        matrix[i] = values

    # Get gold span
    primary = [a for a in annotations if a['span_type'] == 'primary']
    gold = primary[0] if primary else None

    fig, ax = plt.subplots(figsize=(14, 4))

    # Create heatmap
    cmap = LinearSegmentedColormap.from_list('custom',
                                              ['#f8f9fa', '#3498db', '#2c3e50'])
    im = ax.imshow(matrix, aspect='auto', cmap=cmap)

    # Mark gold span
    if gold:
        gold_start = gold['paragraph_start'] - 1  # 0-indexed
        gold_end = gold['paragraph_end'] - 1
        rect = mpatches.Rectangle((gold_start - 0.5, -0.5),
                                   gold_end - gold_start + 1, n_feat,
                                   linewidth=3, edgecolor=COLORS['gold_span'],
                                   facecolor='none')
        ax.add_patch(rect)

    # Labels
    ax.set_yticks(range(n_feat))
    ax.set_yticklabels(display_names, fontsize=10)

    # Show subset of x labels
    step = max(1, n_para // 20)
    ax.set_xticks(range(0, n_para, step))
    ax.set_xticklabels([indices[i] for i in range(0, n_para, step)], fontsize=9)

    ax.set_xlabel('Paragraph Index', fontsize=12)
    ax.set_title(f'Feature Profile: {story_id}', fontsize=14)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Normalized Value', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved heatmap figure to {output_path}")


def figure_evaluation_comparison(aggregate_path: str,
                                 output_path: str) -> None:
    """
    Generate Figure 4: Evaluation metrics comparison across methods.
    """
    if not HAS_MATPLOTLIB or not HAS_NUMPY:
        print("Skipping figure: matplotlib/numpy not available")
        return

    # Load aggregate results
    aggregates = {}
    with open(aggregate_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            method = row['method']
            aggregates[method] = {
                'hit_at_1': float(row['hit_at_1']),
                'recall_at_3': float(row['recall_at_3']),
                'recall_at_5': float(row['recall_at_5']),
                'mrr': float(row['mrr'])
            }

    methods = ['end_baseline', 'change_magnitude', 'smoothed_change', 'salience_removal']
    method_labels = ['End\nBaseline', 'Change\nMagnitude', 'Smoothed\nChange', 'Salience\nRemoval']
    metrics = ['hit_at_1', 'recall_at_3', 'recall_at_5', 'mrr']
    metric_labels = ['Hit@1', 'Recall@3', 'Recall@5', 'MRR']

    x = np.arange(len(methods))
    width = 0.2

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = ['#3498db', '#2ecc71', '#f39c12', '#9b59b6']

    for i, (metric, label, color) in enumerate(zip(metrics, metric_labels, colors)):
        values = [aggregates.get(m, {}).get(metric, 0) for m in methods]
        ax.bar(x + i * width, values, width, label=label, color=color, alpha=0.8)

    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Turning Point Detection: Method Comparison', fontsize=14)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(method_labels, fontsize=10)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved comparison figure to {output_path}")


def generate_all_figures(features_path: str,
                         annotations_path: str,
                         results_path: Optional[str],
                         output_dir: str,
                         story_filter: Optional[str] = None) -> None:
    """
    Generate all figures for the paper.

    Args:
        features_path: Path to features CSV
        annotations_path: Path to annotations CSV
        results_path: Path to results CSV (optional)
        output_dir: Output directory for figures
        story_filter: Optional specific story to process
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    features_by_story = load_features(features_path)
    annotations_by_story = load_annotations(annotations_path)

    results_by_story = {}
    if results_path and Path(results_path).exists():
        results_by_story = load_results(results_path)

    # Filter stories if specified
    if story_filter:
        stories = [story_filter] if story_filter in features_by_story else []
    else:
        stories = list(features_by_story.keys())

    if not stories:
        print("No stories to process")
        return

    # Generate per-story figures
    for story_id in stories:
        print(f"\nGenerating figures for: {story_id}")

        features = features_by_story.get(story_id, [])
        annotations = annotations_by_story.get(story_id, [])
        predictions = results_by_story.get(story_id, {})

        if not features:
            print(f"  No features for {story_id}")
            continue

        # Figure 1: Timeline
        if predictions:
            figure_story_timeline(
                features, annotations, predictions, story_id,
                str(output_dir / f"{story_id}_timeline.png")
            )

        # Figure 2: Change scores
        figure_change_scores(
            features, annotations, story_id,
            str(output_dir / f"{story_id}_change_scores.png")
        )

        # Figure 3: Feature heatmap
        figure_feature_heatmap(
            features, annotations, story_id,
            str(output_dir / f"{story_id}_heatmap.png")
        )

    # Figure 4: Method comparison (if aggregate results exist)
    aggregate_path = results_path.replace('.csv', '_aggregate.csv') if results_path else None
    if aggregate_path and Path(aggregate_path).exists():
        figure_evaluation_comparison(
            aggregate_path,
            str(output_dir / "method_comparison.png")
        )


def main():
    parser = argparse.ArgumentParser(
        description="Generate figures for DHQ paper"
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
        '--results', '-r',
        help='Path to results CSV file (optional)'
    )
    parser.add_argument(
        '--output_dir', '-o',
        default='figures',
        help='Output directory for figures (default: figures)'
    )
    parser.add_argument(
        '--story', '-s',
        help='Generate figures for specific story only'
    )

    args = parser.parse_args()

    if not HAS_MATPLOTLIB:
        print("Error: matplotlib is required. Install with: pip install matplotlib")
        return 1

    generate_all_figures(
        args.features,
        args.annotations,
        args.results,
        args.output_dir,
        args.story
    )

    return 0


if __name__ == '__main__':
    exit(main())
