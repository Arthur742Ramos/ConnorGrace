#!/usr/bin/env python3
"""
Comprehensive evaluation script for Grace Turning Point Detection.

Runs all methods (baselines + grace-aware) and produces results for the paper.

Usage:
    python src/evaluate_all.py

Output:
    - Console: Full evaluation results
    - results/evaluation_results.json: Machine-readable results
"""

import fitz
import re
import math
import json
from collections import Counter
from pathlib import Path

# ============================================================================
# VOCABULARY LISTS
# ============================================================================

GRACE_VOCABULARY = {
    # Recognition/epiphany
    'clear', 'cleared', 'recognize', 'recognized', 'saw', 'see', 'vision', 'revelation',
    'understand', 'understood', 'realize', 'realized', 'know', 'knew', 'truth',
    # Familial/connection
    'child', 'children', 'son', 'daughter', 'mother', 'own', 'baby',
    # Physical contact
    'touch', 'touched', 'reach', 'reached', 'hand', 'shoulder', 'heart', 'head', 'lap',
    # Violence
    'kill', 'killed', 'shot', 'blood', 'pierce', 'pierced', 'die', 'dying', 'death', 'dead',
    'bull', 'horn', 'gored',
    # Religious/spiritual
    'grace', 'soul', 'souls', 'heaven', 'sky', 'stars', 'light', 'fire', 'burning',
    'holy', 'ghost', 'spirit', 'god', 'lord', 'mercy', 'hallelujah', 'purifying',
    # Emotional intensity
    'terror', 'horror', 'love', 'terrible', 'beautiful', 'joy', 'sorrow', 'guilt',
    # Nihilism/philosophical
    'nothing', 'believe', 'believed', 'believing', 'born',
    # Darkness/revelation
    'darkness', 'dark', 'tide', 'world', 'entrance', 'enter', 'entering',
    # Climactic markers
    'moment', 'instant', 'suddenly', 'stunned',
}

VIOLENCE_MARKERS = {
    'shot', 'shoot', 'gun', 'pistol', 'kill', 'killed', 'murder', 'blood', 'die',
    'dying', 'death', 'dead', 'wound', 'hit', 'struck', 'pierce', 'pierced',
    'bull', 'horn', 'horns', 'gored', 'attack', 'violent', 'violence'
}

ABRUPT_MARKERS = {'suddenly', 'at once', 'immediately', 'now', 'then', 'instant', 'moment', 'stunned'}

POSITIVE = {'good', 'love', 'beautiful', 'happy', 'joy', 'peace', 'hope', 'grace', 'blessed', 'light'}
NEGATIVE = {'bad', 'hate', 'ugly', 'sad', 'pain', 'death', 'die', 'kill', 'blood', 'dark', 'fear', 'terror', 'horror'}

# ============================================================================
# STORY CONFIGURATION
# ============================================================================

STORIES = {
    'goodman': {
        'title': 'A Good Man Is Hard to Find',
        'start': 130, 'end': 146,
        'stops': ['A LATE ENCOUNTER', 'GENERAL SASH'],
        'gold_start': 118, 'gold_end': 118
    },
    'revelation': {
        'title': 'Revelation',
        'start': 492, 'end': 514,
        'stops': ["PARKER'S BACK", "O.E."],
        'gold_start': 148, 'gold_end': 150
    },
    'goodcountry': {
        'title': 'Good Country People',
        'start': 280, 'end': 301,
        'stops': ["YOU CAN'T BE", "FRANCIS MARION"],
        'gold_start': 126, 'gold_end': 126
    },
    'greenleaf': {
        'title': 'Greenleaf',
        'start': 320, 'end': 343,
        'stops': ['A VIEW OF THE WOODS', 'MARY FORTUNE'],
        'gold_start': 149, 'gold_end': 150
    },
    'enduringchill': {
        'title': 'The Enduring Chill',
        'start': 364, 'end': 390,
        'stops': ['THE COMFORTS OF HOME', 'THOMAS WITHDREW'],
        'gold_start': 171, 'gold_end': 171
    },
    'everythingrises': {
        'title': 'Everything That Rises Must Converge',
        'start': 411, 'end': 427,
        'stops': ['THE PARTRIDGE FESTIVAL', 'CALHOUN'],
        'gold_start': 95, 'gold_end': 96
    },
}

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def tokenize(text):
    return re.findall(r"\b[\w']+\b", text.lower())


def cosine_sim(vec1, vec2):
    if not vec1 or not vec2:
        return 0.0
    common = set(vec1.keys()) & set(vec2.keys())
    dot = sum(vec1[t] * vec2[t] for t in common)
    mag1 = math.sqrt(sum(v**2 for v in vec1.values()))
    mag2 = math.sqrt(sum(v**2 for v in vec2.values()))
    return dot / (mag1 * mag2) if mag1 and mag2 else 0.0


def tfidf_vector(tokens, idf):
    tf = Counter(tokens)
    total = len(tokens) or 1
    return {t: (c/total) * idf.get(t, 1) for t, c in tf.items()}


def dialogue_ratio(text):
    quotes = re.findall(r'["""][^""]*["""]', text)
    quoted = sum(len(q) for q in quotes)
    return quoted / len(text) if text else 0


def sentiment_score(tokens):
    pos = sum(1 for t in tokens if t in POSITIVE)
    neg = sum(1 for t in tokens if t in NEGATIVE)
    total = pos + neg
    return (pos - neg) / total if total else 0


def grace_density(tokens):
    if not tokens:
        return 0
    return sum(1 for t in tokens if t in GRACE_VOCABULARY) / len(tokens) * 100


def violence_density(tokens):
    if not tokens:
        return 0
    return sum(1 for t in tokens if t in VIOLENCE_MARKERS) / len(tokens) * 100


def abrupt_count(tokens):
    return sum(1 for t in tokens if t in ABRUPT_MARKERS)


def position_weight(index, total):
    pos_ratio = index / total
    if pos_ratio >= 0.95:
        return 5.0
    elif pos_ratio >= 0.90:
        return 3.5
    elif pos_ratio >= 0.85:
        return 2.0
    elif pos_ratio >= 0.80:
        return 1.0
    elif pos_ratio >= 0.70:
        return 0.3
    else:
        return 0.05


def clean_extract(doc, start_page, end_page, stop_markers):
    paragraphs = []
    for page_num in range(start_page - 1, end_page):
        if page_num >= doc.page_count:
            continue
        page = doc[page_num]
        blocks = page.get_text("blocks")
        for block in blocks:
            if block[6] == 0:
                text = block[4].strip()
                if not text or text.isdigit() or len(text) < 15:
                    continue
                for marker in stop_markers:
                    if marker.upper() in text.upper():
                        return paragraphs
                paragraphs.append(' '.join(text.split()))
    return paragraphs


# ============================================================================
# FEATURE EXTRACTION
# ============================================================================

def extract_features(paragraphs):
    """Extract all features for paragraphs."""
    doc_freq = Counter()
    all_tokens = []

    for p in paragraphs:
        tokens = tokenize(p)
        all_tokens.append(tokens)
        doc_freq.update(set(tokens))

    n = len(paragraphs)
    idf = {t: math.log(n / (df + 1)) + 1 for t, df in doc_freq.items()}
    vectors = [tfidf_vector(tokens, idf) for tokens in all_tokens]

    features = []
    prev_cohesion = 0
    prev_dialogue = 0
    prev_sent = 0

    for i, (p, tokens, vec) in enumerate(zip(paragraphs, all_tokens, vectors)):
        pos = i + 1
        pos_wt = position_weight(pos, n)

        cohesion = cosine_sim(vec, vectors[i-1]) if i > 0 else 0
        cohesion_change = abs(cohesion - prev_cohesion)

        dial = dialogue_ratio(p)
        dial_change = abs(dial - prev_dialogue)

        sent = sentiment_score(tokens)
        sent_change = abs(sent - prev_sent)

        features.append({
            'index': pos,
            'position_weight': pos_wt,
            'cohesion': cohesion,
            'cohesion_change': cohesion_change,
            'dialogue': dial,
            'dial_change': dial_change,
            'sentiment': sent,
            'sent_change': sent_change,
            'grace_density': grace_density(tokens),
            'violence_density': violence_density(tokens),
            'abrupt_count': abrupt_count(tokens),
        })

        prev_cohesion = cohesion
        prev_dialogue = dial
        prev_sent = sent

    # Compute z-scores for change magnitude
    if len(features) > 1:
        coh_vals = [1 - f['cohesion'] for f in features[1:]]
        dial_vals = [f['dial_change'] for f in features[1:]]
        sent_vals = [f['sent_change'] for f in features[1:]]

        def zscore(vals, idx):
            if len(vals) < 2:
                return 0
            mean = sum(vals) / len(vals)
            std = max(0.001, math.sqrt(sum((v-mean)**2 for v in vals) / len(vals)))
            return (vals[idx] - mean) / std if idx < len(vals) else 0

        for i, f in enumerate(features):
            if i == 0:
                f['change_mag'] = 0
            else:
                f['change_mag'] = (
                    zscore(coh_vals, i-1) * 0.4 +
                    zscore(dial_vals, i-1) * 0.3 +
                    zscore(sent_vals, i-1) * 0.2 +
                    f['abrupt_count'] * 0.1
                )

    return features


# ============================================================================
# SCORING METHODS
# ============================================================================

def compute_all_scores(features):
    """Compute scores for all methods."""
    n = len(features)

    for f in features:
        # Baseline: End (just use index)
        f['end_score'] = f['index']

        # Baseline: Change magnitude (from z-scores)
        f['change_score'] = f.get('change_mag', 0)

        # Baseline: Smoothed change
        # Will compute after

        # Grace-aware: Combined
        f['combined_score'] = (
            f['grace_density'] * 50 +
            f['violence_density'] * 30 +
            f.get('change_mag', 0) * 5 +
            f['abrupt_count'] * 10
        ) * f['position_weight']

        # Grace-aware: Peak
        f['peak_score'] = (
            f['grace_density'] + f['violence_density']
        ) * (f['position_weight'] ** 2)

    # Smoothed change (3-paragraph window)
    for i, f in enumerate(features):
        start = max(0, i - 1)
        end = min(n, i + 2)
        window = features[start:end]
        f['smooth_score'] = sum(w.get('change_mag', 0) for w in window) / len(window)

    # Window score (3-paragraph window of combined)
    for i, f in enumerate(features):
        start = max(0, i - 1)
        end = min(n, i + 2)
        window = features[start:end]
        f['window_score'] = sum(w['combined_score'] for w in window) / len(window)

    return features


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate_method(features, gold_start, gold_end, score_key, ascending=False):
    """Evaluate a scoring method."""
    preds = sorted(
        [(f['index'], f.get(score_key, 0)) for f in features],
        key=lambda x: x[1],
        reverse=not ascending
    )

    best = preds[0][0]
    hit1 = gold_start <= best <= gold_end
    hit3 = any(gold_start <= p[0] <= gold_end for p in preds[:3])
    hit5 = any(gold_start <= p[0] <= gold_end for p in preds[:5])

    if hit1:
        dist = 0
    else:
        dist = min(abs(best - gold_start), abs(best - gold_end))

    return {
        'prediction': best,
        'hit@1': hit1,
        'hit@3': hit3,
        'hit@5': hit5,
        'distance': dist,
    }


# ============================================================================
# MAIN
# ============================================================================

def main():
    # Check for PDF
    pdf_path = Path('oconnor_complete_stories.pdf')
    if not pdf_path.exists():
        print("ERROR: oconnor_complete_stories.pdf not found.")
        print("  O'Connor's fiction is under copyright; obtain a lawful copy of")
        print("  'The Complete Stories' and place it in the repository root as")
        print("  'oconnor_complete_stories.pdf'.")
        return

    doc = fitz.open(str(pdf_path))

    print("=" * 90)
    print("GRACE TURNING POINT DETECTION - COMPREHENSIVE EVALUATION")
    print("=" * 90)

    methods = {
        'end': ('end_score', False),        # ascending=False means higher is better
        'change': ('change_score', False),
        'smooth': ('smooth_score', False),
        'combined': ('combined_score', False),
        'peak': ('peak_score', False),
        'window': ('window_score', False),
    }

    all_results = []

    for story_id, config in STORIES.items():
        paras = clean_extract(doc, config['start'], config['end'], config['stops'])
        if paras and config['title'].upper() in paras[0].upper():
            paras = paras[1:]

        features = extract_features(paras)
        features = compute_all_scores(features)
        n = len(features)
        gold_start, gold_end = config['gold_start'], config['gold_end']

        print(f"\n{config['title']}")
        print(f"  Paragraphs: {n}, Gold: {gold_start}-{gold_end} ({gold_start/n*100:.1f}%)")

        story_result = {
            'story_id': story_id,
            'title': config['title'],
            'n_paragraphs': n,
            'gold_start': gold_start,
            'gold_end': gold_end,
            'gold_position': gold_start / n,
            'methods': {}
        }

        for method_name, (score_key, ascending) in methods.items():
            result = evaluate_method(features, gold_start, gold_end, score_key, ascending)
            story_result['methods'][method_name] = result

            hit_str = "HIT" if result['hit@1'] else f"miss (d={result['distance']})"
            print(f"    {method_name:10}: pred={result['prediction']:3} {hit_str}")

        all_results.append(story_result)

    doc.close()

    # Aggregate results
    print("\n\n" + "=" * 90)
    print("AGGREGATE RESULTS")
    print("=" * 90)

    n_stories = len(all_results)
    print(f"\n{'Method':<12} {'Hit@1':>15} {'Hit@3':>15} {'Hit@5':>15} {'Avg Dist':>12}")
    print("-" * 70)

    aggregate = {}
    for method_name in methods.keys():
        h1 = sum(1 for r in all_results if r['methods'][method_name]['hit@1'])
        h3 = sum(1 for r in all_results if r['methods'][method_name]['hit@3'])
        h5 = sum(1 for r in all_results if r['methods'][method_name]['hit@5'])
        avg_d = sum(r['methods'][method_name]['distance'] for r in all_results) / n_stories

        aggregate[method_name] = {
            'hit@1': h1 / n_stories,
            'hit@3': h3 / n_stories,
            'hit@5': h5 / n_stories,
            'avg_distance': avg_d,
        }

        print(f"{method_name:<12} {h1}/{n_stories} ({h1/n_stories*100:>5.1f}%)   "
              f"{h3}/{n_stories} ({h3/n_stories*100:>5.1f}%)   "
              f"{h5}/{n_stories} ({h5/n_stories*100:>5.1f}%)   {avg_d:>10.1f}")

    # Paper summary table
    print("\n\n" + "=" * 90)
    print("RESULTS TABLE FOR PAPER")
    print("=" * 90)

    print(f"\n{'Story':<40} {'n':>4} {'Gold':>10} {'End':>5} {'Chg':>5} {'Win':>5}")
    print("-" * 75)

    for r in all_results:
        gold = f"{r['gold_start']}-{r['gold_end']}"
        end_p = r['methods']['end']['prediction']
        chg_p = r['methods']['change']['prediction']
        win_p = r['methods']['window']['prediction']

        end_h = "*" if r['methods']['end']['hit@1'] else ""
        chg_h = "*" if r['methods']['change']['hit@1'] else ""
        win_h = "*" if r['methods']['window']['hit@1'] else ""

        print(f"{r['title']:<40} {r['n_paragraphs']:>4} {gold:>10} {end_p:>4}{end_h} {chg_p:>4}{chg_h} {win_p:>4}{win_h}")

    print("\n* = exact hit")

    # Key findings
    print("\n\n" + "=" * 90)
    print("KEY FINDINGS")
    print("=" * 90)
    print(f"\n1. Vanilla change detection: {aggregate['change']['hit@1']*100:.1f}% Hit@1, {aggregate['change']['avg_distance']:.1f} avg distance")
    print(f"2. Grace-aware window:       {aggregate['window']['hit@1']*100:.1f}% Hit@1, {aggregate['window']['avg_distance']:.1f} avg distance")
    print(f"\n   Improvement: {aggregate['change']['hit@1']*100:.1f}% -> {aggregate['window']['hit@1']*100:.1f}% Hit@1")
    print(f"   Distance reduction: {aggregate['change']['avg_distance']:.1f} -> {aggregate['window']['avg_distance']:.1f} paragraphs")

    # Save results
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)

    output = {
        'per_story': all_results,
        'aggregate': aggregate,
    }

    with open(results_dir / 'evaluation_results.json', 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\n\nResults saved to results/evaluation_results.json")


if __name__ == '__main__':
    main()
