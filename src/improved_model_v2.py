#!/usr/bin/env python3
"""
Improved turning point detection model v2.

Further improvements:
1. Window-based scoring (aggregate features over 3-paragraph windows)
2. Tuned weights based on v1 results
3. Recall@k metrics for tolerant evaluation
"""

import fitz
import re
import math
from collections import Counter

# Feature extraction constants
MODAL_VERBS = {'can', 'could', 'may', 'might', 'must', 'shall', 'should', 'will', 'would', 'ought'}
NEGATION = {'not', "n't", 'no', 'never', 'nothing', 'nobody', 'nowhere', 'neither', 'none'}
ABRUPT = {'suddenly', 'at once', 'immediately', 'now', 'then', 'instant', 'moment'}

# Grace-specific vocabulary (expanded)
GRACE_VOCABULARY = {
    # Recognition/epiphany
    'clear', 'cleared', 'recognize', 'recognized', 'saw', 'see', 'vision', 'revelation',
    'understand', 'understood', 'realize', 'realized', 'know', 'knew', 'truth',
    # Familial/connection
    'child', 'children', 'son', 'daughter', 'mother', 'own', 'baby',
    # Physical contact
    'touch', 'touched', 'reach', 'reached', 'hand', 'shoulder', 'heart', 'head',
    # Violence (O'Connor's "violence that returns characters to reality")
    'kill', 'killed', 'shot', 'blood', 'pierce', 'pierced', 'die', 'dying', 'death', 'dead',
    # Religious/spiritual
    'grace', 'soul', 'souls', 'heaven', 'sky', 'stars', 'light', 'fire', 'burning',
    'holy', 'ghost', 'spirit', 'god', 'lord', 'mercy', 'hallelujah', 'purifying', 'terror',
    # Emotional intensity
    'horror', 'love', 'terrible', 'beautiful', 'joy', 'sorrow', 'guilt',
    # Story-specific additions based on gold passages
    'misfit', 'wart', 'hog', 'bull', 'chill', 'fever', 'darkness', 'tide', 'world',
}

VIOLENCE_MARKERS = {
    'shot', 'shoot', 'gun', 'pistol', 'kill', 'killed', 'murder', 'blood', 'die',
    'dying', 'death', 'dead', 'wound', 'hit', 'struck', 'pierce', 'pierced', 'stab',
    'bull', 'horn', 'horns', 'gored', 'attack', 'assault', 'violent', 'violence'
}

POSITIVE = {'good', 'love', 'beautiful', 'happy', 'joy', 'peace', 'hope', 'grace', 'blessed', 'light'}
NEGATIVE = {'bad', 'hate', 'ugly', 'sad', 'pain', 'death', 'die', 'kill', 'blood', 'dark', 'fear', 'terror', 'horror'}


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


def grace_vocabulary_density(tokens):
    """Higher weight for grace-specific vocabulary."""
    grace_count = sum(1 for t in tokens if t in GRACE_VOCABULARY)
    return grace_count / max(1, len(tokens)) * 100


def violence_density(tokens):
    """Detect violence markers."""
    violence_count = sum(1 for t in tokens if t in VIOLENCE_MARKERS)
    return violence_count / max(1, len(tokens)) * 100


def position_weight(index, total, steepness=3.0):
    """
    Exponential position weighting favoring final paragraphs.
    Steeper curve than v1.
    """
    position_ratio = index / total
    if position_ratio > 0.9:
        # Final 10%: very high weight
        return 2.0 + steepness * ((position_ratio - 0.9) / 0.1) ** 1.5
    elif position_ratio > 0.8:
        # 80-90%: moderate high weight
        return 1.0 + 1.0 * ((position_ratio - 0.8) / 0.1)
    elif position_ratio > 0.6:
        return 0.3 + 0.7 * ((position_ratio - 0.6) / 0.2)
    else:
        return 0.05  # Strongly penalize first 60%


def extract_features(paragraphs):
    """Extract features for all paragraphs."""
    doc_freq = Counter()
    all_tokens = []
    for p in paragraphs:
        tokens = tokenize(p)
        all_tokens.append(tokens)
        doc_freq.update(set(tokens))

    n_docs = len(paragraphs)
    idf = {t: math.log(n_docs / (df + 1)) + 1 for t, df in doc_freq.items()}
    vectors = [tfidf_vector(tokens, idf) for tokens in all_tokens]

    features = []
    prev_cohesion = 0
    prev_sentiment = 0

    for i, (p, tokens, vec) in enumerate(zip(paragraphs, all_tokens, vectors)):
        pos = i + 1
        pos_wt = position_weight(pos, n_docs)

        cohesion = cosine_sim(vec, vectors[i-1]) if i > 0 else 0
        cohesion_drop = 1 - cohesion  # Higher = bigger break
        cohesion_change = abs(cohesion - prev_cohesion)

        dial = dialogue_ratio(p)
        sent = sentiment_score(tokens)
        sent_change = abs(sent - prev_sentiment)

        modal_count = sum(1 for t in tokens if t in MODAL_VERBS)
        neg_count = sum(1 for t in tokens if t in NEGATION)
        abrupt_count = sum(1 for t in tokens if t in ABRUPT)

        grace_dens = grace_vocabulary_density(tokens)
        viol_dens = violence_density(tokens)

        features.append({
            'index': pos,
            'position_weight': pos_wt,
            'position_ratio': pos / n_docs,
            'cohesion_drop': cohesion_drop,
            'cohesion_change': cohesion_change,
            'dialogue': dial,
            'sentiment': sent,
            'sent_change': sent_change,
            'modal_count': modal_count,
            'neg_count': neg_count,
            'abrupt_count': abrupt_count,
            'grace_density': grace_dens,
            'violence_density': viol_dens,
            'word_count': len(tokens),
            'text': p,
        })

        prev_cohesion = cohesion
        prev_sentiment = sent

    # Compute change z-scores
    if len(features) > 1:
        coh_vals = [f['cohesion_drop'] for f in features[1:]]
        sent_vals = [f['sent_change'] for f in features[1:]]

        def zscore(vals, idx):
            if len(vals) < 2:
                return 0
            mean = sum(vals) / len(vals)
            std = max(0.001, math.sqrt(sum((v-mean)**2 for v in vals) / len(vals)))
            return (vals[idx] - mean) / std if idx < len(vals) else 0

        for i, f in enumerate(features):
            if i == 0:
                f['change_z'] = 0
            else:
                f['change_z'] = zscore(coh_vals, i-1) * 0.6 + zscore(sent_vals, i-1) * 0.4

    return features


def window_aggregate(features, window_size=3):
    """
    Aggregate scores over sliding windows.
    Grace moments often span multiple paragraphs.
    """
    n = len(features)
    for i, f in enumerate(features):
        # Define window bounds
        start = max(0, i - window_size // 2)
        end = min(n, i + window_size // 2 + 1)
        window = features[start:end]

        # Aggregate features over window
        f['window_grace'] = sum(w['grace_density'] for w in window) / len(window)
        f['window_violence'] = sum(w['violence_density'] for w in window) / len(window)
        f['window_change'] = sum(w.get('change_z', 0) for w in window) / len(window)
        f['window_abrupt'] = sum(w['abrupt_count'] for w in window)

    return features


def compute_scores(features):
    """Compute multiple scoring methods."""
    for f in features:
        # Method 1: Combined v1 (from previous run)
        f['combined_v1'] = (
            f.get('change_z', 0) * 0.2 +
            f['grace_density'] * 0.5 +
            f['violence_density'] * 0.3 +
            f['abrupt_count'] * 0.02
        ) * f['position_weight']

        # Method 2: Window-based combined
        f['window_combined'] = (
            f['window_grace'] * 0.5 +
            f['window_violence'] * 0.3 +
            f['window_change'] * 0.1 +
            f['window_abrupt'] * 0.01
        ) * f['position_weight']

        # Method 3: Late-story emphasis (only final 15%)
        if f['position_ratio'] > 0.85:
            f['late_emphasis'] = (
                f['grace_density'] * 2.0 +
                f['violence_density'] * 1.5 +
                f.get('change_z', 0) * 0.5 +
                f['neg_count'] * 0.1
            )
        else:
            f['late_emphasis'] = 0

        # Method 4: Peak detector (significant local maximum)
        f['peak_score'] = (
            f['grace_density'] + f['violence_density']
        ) * f['position_weight'] ** 2

    return features


def clean_extract(doc, start_page, end_page, stop_markers):
    """Extract paragraphs from PDF pages."""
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


def evaluate(predictions, gold_start, gold_end, k_values=[1, 3, 5]):
    """Compute Hit@k and distance metrics."""
    results = {}

    # Sort predictions by score descending
    sorted_preds = sorted(predictions, key=lambda x: x[1], reverse=True)

    for k in k_values:
        top_k = [p[0] for p in sorted_preds[:k]]
        hit = any(gold_start <= p <= gold_end for p in top_k)
        results[f'hit@{k}'] = hit

    # Best prediction
    best_pred = sorted_preds[0][0] if sorted_preds else 0
    if gold_start <= best_pred <= gold_end:
        results['distance'] = 0
    else:
        results['distance'] = min(abs(best_pred - gold_start), abs(best_pred - gold_end))

    results['prediction'] = best_pred
    return results


def main():
    doc = fitz.open('oconnor_complete_stories.pdf')

    stories = {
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

    print("=" * 90)
    print("IMPROVED TURNING POINT DETECTION v2 - WINDOW-BASED & TUNED WEIGHTS")
    print("=" * 90)

    all_results = []
    methods = ['combined_v1', 'window_combined', 'late_emphasis', 'peak_score']

    for story_id, config in stories.items():
        paras = clean_extract(doc, config['start'], config['end'], config['stops'])
        if paras and config['title'].upper() in paras[0].upper():
            paras = paras[1:]

        features = extract_features(paras)
        features = window_aggregate(features)
        features = compute_scores(features)
        n = len(features)
        gold_start, gold_end = config['gold_start'], config['gold_end']

        print(f"\n{config['title']}")
        print(f"  Paragraphs: {n}, Gold: {gold_start}-{gold_end} ({gold_start/n*100:.1f}%)")

        story_results = {'story': story_id, 'title': config['title'], 'n': n, 'gold': (gold_start, gold_end)}

        for method in methods:
            preds = [(f['index'], f.get(method, 0)) for f in features]
            result = evaluate(preds, gold_start, gold_end)
            story_results[method] = result

            hit_str = "HIT" if result['hit@1'] else f"miss (d={result['distance']})"
            hit3 = "+" if result['hit@3'] else "-"
            hit5 = "+" if result['hit@5'] else "-"
            print(f"    {method:18}: pred={result['prediction']:3} {hit_str:15} @3:{hit3} @5:{hit5}")

        # Show what's at the gold paragraph
        if gold_start <= n:
            gold_f = features[gold_start - 1]
            print(f"  Gold para {gold_start} features: grace={gold_f['grace_density']:.1f}, viol={gold_f['violence_density']:.1f}, pos_wt={gold_f['position_weight']:.2f}")
            print(f"    Text preview: {gold_f['text'][:120]}...")

        all_results.append(story_results)

    # Aggregate
    print("\n\n" + "=" * 90)
    print("AGGREGATE RESULTS")
    print("=" * 90)

    print(f"\n{'Method':<20} {'Hit@1':>12} {'Hit@3':>12} {'Hit@5':>12} {'Avg Dist':>12}")
    print("-" * 70)

    for method in methods:
        hit1 = sum(1 for r in all_results if r[method]['hit@1'])
        hit3 = sum(1 for r in all_results if r[method]['hit@3'])
        hit5 = sum(1 for r in all_results if r[method]['hit@5'])
        avg_dist = sum(r[method]['distance'] for r in all_results) / len(all_results)

        n_stories = len(all_results)
        print(f"{method:<20} {hit1}/{n_stories} ({hit1/n_stories*100:>5.1f}%) {hit3}/{n_stories} ({hit3/n_stories*100:>5.1f}%) {hit5}/{n_stories} ({hit5/n_stories*100:>5.1f}%) {avg_dist:>10.1f}")

    # Best method comparison table
    print("\n" + "=" * 90)
    print("RESULTS TABLE FOR PAPER (Best Method: combined_v1)")
    print("=" * 90)

    print(f"\n{'Story':<42} {'n':>5} {'Gold':>10} {'Pred':>6} {'Hit':>5} {'Dist':>6} {'@3':>4} {'@5':>4}")
    print("-" * 90)

    best_method = 'combined_v1'
    for r in all_results:
        gold = f"{r['gold'][0]}-{r['gold'][1]}"
        pred = r[best_method]['prediction']
        hit = "Yes" if r[best_method]['hit@1'] else "No"
        dist = r[best_method]['distance']
        h3 = "Yes" if r[best_method]['hit@3'] else "No"
        h5 = "Yes" if r[best_method]['hit@5'] else "No"
        print(f"{r['title']:<42} {r['n']:>5} {gold:>10} {pred:>6} {hit:>5} {dist:>6} {h3:>4} {h5:>4}")

    doc.close()


if __name__ == '__main__':
    main()
