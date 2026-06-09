#!/usr/bin/env python3
"""
compute_features.py
Extract interpretable features from paragraphs for turning-point detection.

Features computed (per paragraph):
1. Lexical cohesion: cosine similarity with previous paragraph
2. Modality/negation: counts of modal verbs and negation markers
3. Dialogue density: proportion of text in quotation marks
4. Entity shift: changes in character/entity mentions
5. Discourse markers: counts of transition words
6. Sentiment proxy: lexicon-based valence score

Usage:
    python compute_features.py --input paragraphs.json --output features.csv
    python compute_features.py --input_dir output/ --output features.csv

Author: Arthur F. Ramos
License: MIT
"""

import argparse
import json
import csv
import re
import math
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import Counter
from dataclasses import dataclass, asdict, field


# Lexicons for feature extraction

MODAL_VERBS = {
    'can', 'could', 'may', 'might', 'must', 'shall', 'should', 'will',
    'would', 'ought'
}

NEGATION_MARKERS = {
    'not', "n't", 'no', 'never', 'nothing', 'nobody', 'nowhere', 'neither',
    'none', 'cannot', "can't", "won't", "wouldn't", "couldn't", "shouldn't",
    "don't", "didn't", "doesn't", "isn't", "aren't", "wasn't", "weren't",
    "haven't", "hasn't", "hadn't"
}

DISCOURSE_MARKERS = {
    # Contrast/adversative
    'but', 'however', 'although', 'though', 'yet', 'nevertheless',
    'nonetheless', 'still', 'instead', 'rather',
    # Temporal
    'suddenly', 'now', 'then', 'finally', 'at last', 'immediately',
    'meanwhile', 'afterward', 'before',
    # Additive
    'and', 'also', 'moreover', 'furthermore', 'besides',
    # Causal
    'because', 'therefore', 'thus', 'hence', 'consequently', 'so'
}

# Markers that specifically indicate abrupt transitions
ABRUPT_MARKERS = {
    'suddenly', 'at once', 'immediately', 'in that moment', 'just then',
    'all at once', 'without warning'
}

# Simple sentiment lexicon (positive/negative words)
# Based on simplified AFINN-style valence
POSITIVE_WORDS = {
    'good', 'love', 'beautiful', 'happy', 'joy', 'wonderful', 'great',
    'pleasant', 'peace', 'hope', 'grace', 'blessed', 'kind', 'gentle',
    'warm', 'bright', 'light', 'clear', 'calm', 'safe', 'smile', 'laugh',
    'comfort', 'pleasure', 'delight', 'tender', 'sweet'
}

NEGATIVE_WORDS = {
    'bad', 'hate', 'ugly', 'sad', 'pain', 'terrible', 'awful', 'evil',
    'fear', 'death', 'die', 'kill', 'blood', 'dark', 'cold', 'harsh',
    'violent', 'cruel', 'bitter', 'angry', 'rage', 'horror', 'terror',
    'shock', 'scream', 'cry', 'tears', 'wound', 'hurt', 'suffer', 'agony',
    'hell', 'devil', 'sin', 'guilty', 'shame', 'disgust'
}


@dataclass
class ParagraphFeatures:
    """Features computed for a single paragraph."""
    story_id: str
    paragraph_index: int

    # Basic counts
    word_count: int
    sentence_count: int

    # Lexical cohesion (similarity to previous paragraph)
    cohesion_score: float  # cosine similarity with previous
    cohesion_change: float  # change from previous cohesion

    # Modality and negation
    modal_count: int
    negation_count: int
    modal_density: float  # per 100 words
    negation_density: float

    # Dialogue
    dialogue_ratio: float
    dialogue_change: float  # change from previous

    # Discourse markers
    discourse_marker_count: int
    abrupt_marker_count: int
    contrast_marker_count: int

    # Sentiment
    positive_count: int
    negative_count: int
    sentiment_score: float  # (pos - neg) / total
    sentiment_change: float  # change from previous

    # Composite change score
    change_magnitude: float = 0.0


def tokenize(text: str) -> List[str]:
    """
    Simple word tokenization.

    Args:
        text: Input text

    Returns:
        List of lowercase tokens
    """
    # Remove punctuation and split on whitespace
    text = text.lower()
    tokens = re.findall(r"\b[\w']+\b", text)
    return tokens


def compute_tfidf_vector(tokens: List[str],
                         idf: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """
    Compute TF-IDF vector for tokens.

    Args:
        tokens: List of tokens
        idf: Optional IDF dictionary (if None, uses TF only)

    Returns:
        Dictionary mapping terms to TF-IDF scores
    """
    tf = Counter(tokens)
    total = len(tokens) if tokens else 1

    vector = {}
    for term, count in tf.items():
        term_tf = count / total
        term_idf = idf.get(term, 1.0) if idf else 1.0
        vector[term] = term_tf * term_idf

    return vector


def cosine_similarity(vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
    """
    Compute cosine similarity between two sparse vectors.

    Args:
        vec1: First vector (term -> weight)
        vec2: Second vector (term -> weight)

    Returns:
        Cosine similarity (0 to 1)
    """
    if not vec1 or not vec2:
        return 0.0

    # Get common terms
    common_terms = set(vec1.keys()) & set(vec2.keys())

    # Compute dot product
    dot_product = sum(vec1[t] * vec2[t] for t in common_terms)

    # Compute magnitudes
    mag1 = math.sqrt(sum(v ** 2 for v in vec1.values()))
    mag2 = math.sqrt(sum(v ** 2 for v in vec2.values()))

    if mag1 == 0 or mag2 == 0:
        return 0.0

    return dot_product / (mag1 * mag2)


def count_modal_verbs(tokens: List[str]) -> int:
    """Count modal verb occurrences."""
    return sum(1 for t in tokens if t in MODAL_VERBS)


def count_negation(tokens: List[str]) -> int:
    """Count negation marker occurrences."""
    return sum(1 for t in tokens if t in NEGATION_MARKERS)


def count_discourse_markers(tokens: List[str]) -> Tuple[int, int, int]:
    """
    Count discourse markers.

    Returns:
        Tuple of (total, abrupt, contrast) counts
    """
    total = sum(1 for t in tokens if t in DISCOURSE_MARKERS)
    abrupt = sum(1 for t in tokens if t in ABRUPT_MARKERS)
    contrast = sum(1 for t in tokens if t in {'but', 'however', 'yet', 'though'})
    return total, abrupt, contrast


def compute_dialogue_ratio(text: str) -> float:
    """
    Calculate proportion of text inside quotation marks.
    """
    quotes = re.findall(r'"[^"]*"', text)
    quoted_chars = sum(len(q) for q in quotes)
    total_chars = len(text.strip())
    return quoted_chars / total_chars if total_chars > 0 else 0.0


def compute_sentiment(tokens: List[str]) -> Tuple[int, int, float]:
    """
    Compute simple sentiment metrics.

    Returns:
        Tuple of (positive_count, negative_count, sentiment_score)
    """
    pos = sum(1 for t in tokens if t in POSITIVE_WORDS)
    neg = sum(1 for t in tokens if t in NEGATIVE_WORDS)
    total = pos + neg
    score = (pos - neg) / total if total > 0 else 0.0
    return pos, neg, score


def compute_features_for_story(paragraphs: List[Dict],
                                story_id: str) -> List[ParagraphFeatures]:
    """
    Compute features for all paragraphs in a story.

    Args:
        paragraphs: List of paragraph dictionaries with 'text' and 'index' keys
        story_id: Story identifier

    Returns:
        List of ParagraphFeatures objects
    """
    features_list = []

    # First pass: compute IDF from story corpus
    doc_freq = Counter()
    all_tokens_per_para = []

    for para in paragraphs:
        tokens = tokenize(para.get('text', ''))
        all_tokens_per_para.append(tokens)
        doc_freq.update(set(tokens))

    n_docs = len(paragraphs)
    idf = {term: math.log(n_docs / (df + 1)) + 1 for term, df in doc_freq.items()}

    # Compute TF-IDF vectors
    vectors = [compute_tfidf_vector(tokens, idf) for tokens in all_tokens_per_para]

    # Track previous values for change computation
    prev_cohesion = 0.0
    prev_dialogue = 0.0
    prev_sentiment = 0.0

    # Second pass: compute features
    for i, para in enumerate(paragraphs):
        text = para.get('text', '')
        tokens = all_tokens_per_para[i]
        word_count = len(tokens)
        sentence_count = para.get('sentence_count', 1)

        # Lexical cohesion
        if i == 0:
            cohesion = 0.0
        else:
            cohesion = cosine_similarity(vectors[i], vectors[i - 1])

        cohesion_change = abs(cohesion - prev_cohesion)
        prev_cohesion = cohesion

        # Modality and negation
        modal_count = count_modal_verbs(tokens)
        negation_count = count_negation(tokens)
        modal_density = (modal_count / word_count * 100) if word_count > 0 else 0.0
        negation_density = (negation_count / word_count * 100) if word_count > 0 else 0.0

        # Dialogue
        dialogue_ratio = compute_dialogue_ratio(text)
        dialogue_change = abs(dialogue_ratio - prev_dialogue)
        prev_dialogue = dialogue_ratio

        # Discourse markers
        discourse_total, abrupt_count, contrast_count = count_discourse_markers(tokens)

        # Sentiment
        pos_count, neg_count, sentiment_score = compute_sentiment(tokens)
        sentiment_change = abs(sentiment_score - prev_sentiment)
        prev_sentiment = sentiment_score

        features = ParagraphFeatures(
            story_id=story_id,
            paragraph_index=para.get('index', i + 1),
            word_count=word_count,
            sentence_count=sentence_count,
            cohesion_score=round(cohesion, 4),
            cohesion_change=round(cohesion_change, 4),
            modal_count=modal_count,
            negation_count=negation_count,
            modal_density=round(modal_density, 4),
            negation_density=round(negation_density, 4),
            dialogue_ratio=round(dialogue_ratio, 4),
            dialogue_change=round(dialogue_change, 4),
            discourse_marker_count=discourse_total,
            abrupt_marker_count=abrupt_count,
            contrast_marker_count=contrast_count,
            positive_count=pos_count,
            negative_count=neg_count,
            sentiment_score=round(sentiment_score, 4),
            sentiment_change=round(sentiment_change, 4)
        )

        features_list.append(features)

    # Third pass: compute composite change magnitude
    compute_change_magnitudes(features_list)

    return features_list


def compute_change_magnitudes(features_list: List[ParagraphFeatures]) -> None:
    """
    Compute normalized change magnitude for each paragraph.
    This combines multiple change signals into a single score.

    Modifies features_list in place.
    """
    if len(features_list) < 2:
        return

    # Collect change values
    cohesion_changes = [f.cohesion_change for f in features_list[1:]]
    dialogue_changes = [f.dialogue_change for f in features_list[1:]]
    sentiment_changes = [f.sentiment_change for f in features_list[1:]]

    # Compute standard deviations for normalization
    def std_dev(values):
        if len(values) < 2:
            return 1.0
        mean = sum(values) / len(values)
        variance = sum((v - mean) ** 2 for v in values) / len(values)
        return max(math.sqrt(variance), 0.001)

    cohesion_std = std_dev(cohesion_changes)
    dialogue_std = std_dev(dialogue_changes)
    sentiment_std = std_dev(sentiment_changes)

    # Compute z-scores and combine
    for i, feat in enumerate(features_list):
        if i == 0:
            feat.change_magnitude = 0.0
            continue

        # Z-score each change dimension
        z_cohesion = (1 - feat.cohesion_score) / cohesion_std  # Low cohesion = high change
        z_dialogue = feat.dialogue_change / dialogue_std
        z_sentiment = feat.sentiment_change / sentiment_std

        # Add bonus for abrupt markers
        abrupt_bonus = feat.abrupt_marker_count * 0.5

        # Weighted combination
        feat.change_magnitude = round(
            0.4 * z_cohesion + 0.3 * z_dialogue + 0.2 * z_sentiment + 0.1 * abrupt_bonus,
            4
        )


def save_features_csv(features_list: List[ParagraphFeatures],
                      output_path: str) -> None:
    """
    Save features to CSV file.

    Args:
        features_list: List of ParagraphFeatures objects
        output_path: Path to output CSV file
    """
    if not features_list:
        print("No features to save")
        return

    fieldnames = list(asdict(features_list[0]).keys())

    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for feat in features_list:
            writer.writerow(asdict(feat))

    print(f"Saved features to {output_path}")


def load_paragraphs_json(json_path: str) -> Tuple[str, List[Dict]]:
    """
    Load paragraphs from JSON file.

    Args:
        json_path: Path to JSON file

    Returns:
        Tuple of (story_id, list of paragraph dicts)
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    return data.get('story_id', 'unknown'), data.get('paragraphs', [])


def process_story_json(json_path: str) -> List[ParagraphFeatures]:
    """
    Process a single story JSON file.

    Args:
        json_path: Path to paragraphs JSON file

    Returns:
        List of ParagraphFeatures
    """
    story_id, paragraphs = load_paragraphs_json(json_path)
    return compute_features_for_story(paragraphs, story_id)


def process_directory(input_dir: str, output_path: str) -> None:
    """
    Process all paragraph JSON files in a directory.

    Args:
        input_dir: Directory containing *_paragraphs.json files
        output_path: Path to output CSV file
    """
    input_dir = Path(input_dir)
    all_features = []

    for json_file in sorted(input_dir.glob('*_paragraphs.json')):
        print(f"Processing: {json_file.name}")
        features = process_story_json(str(json_file))
        all_features.extend(features)
        print(f"  -> {len(features)} paragraphs")

    save_features_csv(all_features, output_path)
    print(f"\nTotal: {len(all_features)} paragraphs processed")


def main():
    parser = argparse.ArgumentParser(
        description="Extract features from paragraph JSON files"
    )

    parser.add_argument(
        '--input', '-i',
        help='Input paragraphs JSON file (single story)'
    )
    parser.add_argument(
        '--input_dir', '-d',
        help='Input directory containing *_paragraphs.json files'
    )
    parser.add_argument(
        '--output', '-o',
        default='features.csv',
        help='Output CSV file (default: features.csv)'
    )

    args = parser.parse_args()

    if args.input:
        features = process_story_json(args.input)
        save_features_csv(features, args.output)
    elif args.input_dir:
        process_directory(args.input_dir, args.output)
    else:
        parser.print_help()
        print("\nError: Either --input or --input_dir is required")
        return 1

    return 0


if __name__ == '__main__':
    exit(main())
