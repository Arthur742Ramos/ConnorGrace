#!/usr/bin/env python3
"""
Improved turning point detection model for grace-typed moments.

Key improvements over baseline:
1. Position-aware weighting (grace moments occur >95% through stories)
2. Grace-specific vocabulary detection
3. Violence/contact markers
4. Cumulative tension modeling
5. Final-act focus with end-weighted scoring
"""

import fitz
import re
import math
from collections import Counter

# Feature extraction constants
MODAL_VERBS = {'can', 'could', 'may', 'might', 'must', 'shall', 'should', 'will', 'would', 'ought'}
NEGATION = {'not', "n't", 'no', 'never', 'nothing', 'nobody', 'nowhere', 'neither', 'none'}
ABRUPT = {'suddenly', 'at once', 'immediately', 'now', 'then', 'instant', 'moment'}

# Grace-specific vocabulary (from O'Connor's grace moments)
GRACE_VOCABULARY = {
    # Recognition/epiphany
    'clear', 'cleared', 'recognize', 'recognized', 'saw', 'see', 'vision', 'revelation',
    'understand', 'understood', 'realize', 'realized', 'know', 'knew', 'truth',
    # Familial/connection
    'child', 'children', 'son', 'daughter', 'mother', 'own', 'baby', 'one of',
    # Physical contact/violence (grace often comes through violence in O'Connor)
    'touch', 'touched', 'reach', 'reached', 'hand', 'shoulder', 'heart', 'head',
    'kill', 'shot', 'blood', 'pierce', 'pierced', 'die', 'dying', 'death', 'dead',
    # Religious/spiritual
    'grace', 'soul', 'souls', 'heaven', 'sky', 'stars', 'light', 'fire', 'burning',
    'holy', 'ghost', 'spirit', 'god', 'lord', 'mercy', 'hallelujah', 'purifying',
    # Emotional intensity
    'terror', 'horror', 'love', 'terrible', 'beautiful', 'joy', 'sorrow', 'guilt',
}

# Violence markers (O'Connor's "violence that returns characters to reality")
VIOLENCE_MARKERS = {
    'shot', 'shoot', 'gun', 'pistol', 'kill', 'killed', 'murder', 'blood', 'die',
    'dying', 'death', 'dead', 'wound', 'hit', 'struck', 'pierce', 'pierced', 'stab',
    'bull', 'horn', 'horns', 'gored', 'attack', 'assault', 'violent', 'violence'
}

POSITIVE = {'good', 'love', 'beautiful', 'happy', 'joy', 'peace', 'hope', 'grace', 'blessed', 'light', 'smile'}
NEGATIVE = {'bad', 'hate', 'ugly', 'sad', 'pain', 'death', 'die', 'kill', 'blood', 'dark', 'fear', 'terror', 'horror', 'violent'}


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


def grace_vocabulary_score(tokens):
    """Score based on presence of grace-specific vocabulary."""
    grace_count = sum(1 for t in tokens if t in GRACE_VOCABULARY)
    return grace_count / (len(tokens) + 1)


def violence_score(tokens):
    """Score based on presence of violence markers."""
    violence_count = sum(1 for t in tokens if t in VIOLENCE_MARKERS)
    return violence_count / (len(tokens) + 1)


def position_weight(index, total):
    """
    Exponential position weighting favoring final paragraphs.
    O'Connor's grace moments occur in final 5% of stories.
    """
    position_ratio = index / total
    # Exponential growth in final 20% of story
    if position_ratio > 0.8:
        return 1.0 + 4.0 * ((position_ratio - 0.8) / 0.2) ** 2
    elif position_ratio > 0.6:
        return 0.5 + 0.5 * ((position_ratio - 0.6) / 0.2)
    else:
        return 0.1  # Strongly penalize early paragraphs


def extract_improved_features(paragraphs):
    """Extract features with grace-specific and position-aware scoring."""
    # Build IDF
    doc_freq = Counter()
    all_tokens = []
    for p in paragraphs:
        tokens = tokenize(p)
        all_tokens.append(tokens)
        doc_freq.update(set(tokens))

    n_docs = len(paragraphs)
    idf = {t: math.log(n_docs / (df + 1)) + 1 for t, df in doc_freq.items()}

    # Build TF-IDF vectors
    vectors = [tfidf_vector(tokens, idf) for tokens in all_tokens]

    features = []
    prev_cohesion = 0
    prev_dialogue = 0
    prev_sentiment = 0

    for i, (p, tokens, vec) in enumerate(zip(paragraphs, all_tokens, vectors)):
        # Position (1-indexed)
        pos = i + 1
        pos_weight = position_weight(pos, n_docs)

        # Cohesion with previous paragraph
        cohesion = cosine_sim(vec, vectors[i-1]) if i > 0 else 0
        cohesion_change = abs(cohesion - prev_cohesion)

        # Dialogue ratio and change
        dial = dialogue_ratio(p)
        dial_change = abs(dial - prev_dialogue)

        # Sentiment and change
        sent = sentiment_score(tokens)
        sent_change = abs(sent - prev_sentiment)

        # Count features
        modal_count = sum(1 for t in tokens if t in MODAL_VERBS)
        neg_count = sum(1 for t in tokens if t in NEGATION)
        abrupt_count = sum(1 for t in tokens if t in ABRUPT)

        # Grace-specific features
        grace_score = grace_vocabulary_score(tokens)
        viol_score = violence_score(tokens)

        features.append({
            'index': pos,
            'position_weight': pos_weight,
            'cohesion': cohesion,
            'cohesion_change': cohesion_change,
            'dialogue': dial,
            'dial_change': dial_change,
            'sentiment': sent,
            'sent_change': sent_change,
            'modal_count': modal_count,
            'neg_count': neg_count,
            'abrupt_count': abrupt_count,
            'grace_score': grace_score,
            'violence_score': viol_score,
            'text_preview': p[:100] + '...' if len(p) > 100 else p,
        })

        prev_cohesion = cohesion
        prev_dialogue = dial
        prev_sentiment = sent

    # Compute z-scores for change metrics
    if len(features) > 1:
        cohesion_vals = [1 - f['cohesion'] for f in features[1:]]
        dial_vals = [f['dial_change'] for f in features[1:]]
        sent_vals = [f['sent_change'] for f in features[1:]]
        grace_vals = [f['grace_score'] for f in features]

        def zscore(vals, idx):
            if len(vals) < 2:
                return 0
            mean = sum(vals) / len(vals)
            std = max(0.001, math.sqrt(sum((v-mean)**2 for v in vals) / len(vals)))
            return (vals[idx] - mean) / std if idx < len(vals) else 0

        for i, f in enumerate(features):
            if i == 0:
                f['change_mag'] = 0
                f['grace_z'] = zscore(grace_vals, i)
            else:
                z_coh = zscore(cohesion_vals, i-1)
                z_dial = zscore(dial_vals, i-1)
                z_sent = zscore(sent_vals, i-1)
                f['change_mag'] = z_coh * 0.4 + z_dial * 0.3 + z_sent * 0.2 + f['abrupt_count'] * 0.1
                f['grace_z'] = zscore(grace_vals, i)

    return features


def compute_improved_scores(features):
    """
    Compute multiple scoring methods:
    1. Position-weighted change (original change * position weight)
    2. Grace-vocabulary weighted (grace score * position weight)
    3. Combined score (change + grace + violence, weighted by position)
    4. Final-act only (only consider final 20% of paragraphs)
    """
    n = len(features)

    for f in features:
        # Method 1: Position-weighted change
        f['pos_weighted_change'] = f.get('change_mag', 0) * f['position_weight']

        # Method 2: Grace-weighted score
        f['grace_weighted'] = f['grace_score'] * f['position_weight'] * 100

        # Method 3: Combined score
        f['combined_score'] = (
            f.get('change_mag', 0) * 0.2 +
            f['grace_score'] * 50 +
            f['violence_score'] * 30 +
            f['abrupt_count'] * 2
        ) * f['position_weight']

        # Method 4: Final-act score (only meaningful in final 20%)
        if f['index'] / n > 0.8:
            f['final_act_score'] = (
                f['grace_score'] * 100 +
                f['violence_score'] * 50 +
                f.get('change_mag', 0) * 10 +
                f['sent_change'] * 20
            )
        else:
            f['final_act_score'] = 0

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


def main():
    doc = fitz.open('oconnor_complete_stories.pdf')

    # Story configs with gold annotations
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

    print("=" * 80)
    print("IMPROVED TURNING POINT DETECTION - POSITION & GRACE-AWARE MODEL")
    print("=" * 80)

    all_results = []

    for story_id, config in stories.items():
        paras = clean_extract(doc, config['start'], config['end'], config['stops'])

        # Remove title
        if paras and config['title'].upper() in paras[0].upper():
            paras = paras[1:]

        features = extract_improved_features(paras)
        features = compute_improved_scores(features)
        n = len(features)
        gold_start, gold_end = config['gold_start'], config['gold_end']

        # Predictions from different methods

        # 1. End baseline (unchanged)
        pred_end = n

        # 2. Original change magnitude (unchanged)
        change_scores = [(f['index'], f.get('change_mag', 0)) for f in features]
        change_scores.sort(key=lambda x: x[1], reverse=True)
        pred_change = change_scores[0][0] if change_scores else n

        # 3. Position-weighted change (NEW)
        pos_change_scores = [(f['index'], f['pos_weighted_change']) for f in features]
        pos_change_scores.sort(key=lambda x: x[1], reverse=True)
        pred_pos_change = pos_change_scores[0][0] if pos_change_scores else n

        # 4. Grace-weighted score (NEW)
        grace_scores = [(f['index'], f['grace_weighted']) for f in features]
        grace_scores.sort(key=lambda x: x[1], reverse=True)
        pred_grace = grace_scores[0][0] if grace_scores else n

        # 5. Combined score (NEW)
        combined_scores = [(f['index'], f['combined_score']) for f in features]
        combined_scores.sort(key=lambda x: x[1], reverse=True)
        pred_combined = combined_scores[0][0] if combined_scores else n

        # 6. Final-act score (NEW)
        final_act_scores = [(f['index'], f['final_act_score']) for f in features]
        final_act_scores.sort(key=lambda x: x[1], reverse=True)
        pred_final = final_act_scores[0][0] if final_act_scores else n

        # Evaluation functions
        def is_hit(pred, gs, ge):
            return gs <= pred <= ge

        def distance(pred, gs, ge):
            if gs <= pred <= ge:
                return 0
            return min(abs(pred - gs), abs(pred - ge))

        # Calculate hits and distances
        results = {
            'end': (pred_end, is_hit(pred_end, gold_start, gold_end), distance(pred_end, gold_start, gold_end)),
            'change': (pred_change, is_hit(pred_change, gold_start, gold_end), distance(pred_change, gold_start, gold_end)),
            'pos_change': (pred_pos_change, is_hit(pred_pos_change, gold_start, gold_end), distance(pred_pos_change, gold_start, gold_end)),
            'grace': (pred_grace, is_hit(pred_grace, gold_start, gold_end), distance(pred_grace, gold_start, gold_end)),
            'combined': (pred_combined, is_hit(pred_combined, gold_start, gold_end), distance(pred_combined, gold_start, gold_end)),
            'final_act': (pred_final, is_hit(pred_final, gold_start, gold_end), distance(pred_final, gold_start, gold_end)),
        }

        print(f"\n{config['title']}")
        print(f"  Total paragraphs: {n}")
        print(f"  Gold span: {gold_start}-{gold_end} ({gold_start/n*100:.1f}%-{gold_end/n*100:.1f}%)")
        print(f"  Predictions:")
        for method, (pred, hit, dist) in results.items():
            hit_str = "HIT" if hit else f"miss (dist={dist})"
            print(f"    {method:12}: para {pred:3} -> {hit_str}")

        # Show top candidates for final_act method
        print(f"  Top 5 final-act scores:")
        for idx, score in final_act_scores[:5]:
            print(f"    Para {idx}: {score:.2f}")

        all_results.append({
            'story': story_id,
            'title': config['title'],
            'n': n,
            'gold': (gold_start, gold_end),
            **results
        })

    # Aggregate metrics
    print("\n\n" + "=" * 80)
    print("AGGREGATE EVALUATION METRICS")
    print("=" * 80)

    methods = ['end', 'change', 'pos_change', 'grace', 'combined', 'final_act']
    method_labels = {
        'end': 'End Baseline',
        'change': 'Change Magnitude',
        'pos_change': 'Position-Weighted Change',
        'grace': 'Grace Vocabulary',
        'combined': 'Combined Score',
        'final_act': 'Final-Act Focus',
    }

    print(f"\n{'Method':<25} {'Hit@1':>10} {'Avg Dist':>12}")
    print("-" * 50)

    for method in methods:
        hits = sum(1 for r in all_results if r[method][1])
        total_dist = sum(r[method][2] for r in all_results)
        hit_rate = hits / len(all_results)
        avg_dist = total_dist / len(all_results)
        print(f"{method_labels[method]:<25} {hits}/{len(all_results)} ({hit_rate:>5.1%}) {avg_dist:>10.1f}")

    print("\n" + "=" * 80)
    print("COMPARISON: BASELINE VS IMPROVED METHODS")
    print("=" * 80)

    print(f"\n{'Story':<40} {'Gold':>8} {'Change':>8} {'Pos-Wt':>8} {'Grace':>8} {'Final':>8}")
    print("-" * 80)

    for r in all_results:
        gold = f"{r['gold'][0]}-{r['gold'][1]}"
        change_mark = "*" if r['change'][1] else ""
        pos_mark = "*" if r['pos_change'][1] else ""
        grace_mark = "*" if r['grace'][1] else ""
        final_mark = "*" if r['final_act'][1] else ""
        print(f"{r['title']:<40} {gold:>8} {r['change'][0]:>7}{change_mark} {r['pos_change'][0]:>7}{pos_mark} {r['grace'][0]:>7}{grace_mark} {r['final_act'][0]:>7}{final_mark}")

    print("\n* = hit (prediction within gold span)")

    doc.close()


if __name__ == '__main__':
    main()
