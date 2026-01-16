#!/usr/bin/env python3
"""
Run real evaluation on O'Connor stories using extracted text.
"""

import fitz
import re
import math
from collections import Counter

# Feature extraction constants
MODAL_VERBS = {'can', 'could', 'may', 'might', 'must', 'shall', 'should', 'will', 'would', 'ought'}
NEGATION = {'not', "n't", 'no', 'never', 'nothing', 'nobody', 'nowhere', 'neither', 'none'}
ABRUPT = {'suddenly', 'at once', 'immediately', 'now', 'then'}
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
    quotes = re.findall(r'[""\u201c][^""\u201d]*[""\u201d]', text)
    quoted = sum(len(q) for q in quotes)
    return quoted / len(text) if text else 0


def sentiment_score(tokens):
    pos = sum(1 for t in tokens if t in POSITIVE)
    neg = sum(1 for t in tokens if t in NEGATIVE)
    total = pos + neg
    return (pos - neg) / total if total else 0


def extract_features(paragraphs):
    """Extract features for all paragraphs"""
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
        # Cohesion
        cohesion = cosine_sim(vec, vectors[i-1]) if i > 0 else 0
        cohesion_change = abs(cohesion - prev_cohesion)

        # Dialogue
        dial = dialogue_ratio(p)
        dial_change = abs(dial - prev_dialogue)

        # Sentiment
        sent = sentiment_score(tokens)
        sent_change = abs(sent - prev_sentiment)

        # Modals and negation
        modal_count = sum(1 for t in tokens if t in MODAL_VERBS)
        neg_count = sum(1 for t in tokens if t in NEGATION)
        abrupt_count = sum(1 for t in tokens if t in ABRUPT)

        features.append({
            'index': i + 1,
            'cohesion': cohesion,
            'cohesion_change': cohesion_change,
            'dialogue': dial,
            'dial_change': dial_change,
            'sentiment': sent,
            'sent_change': sent_change,
            'modal_count': modal_count,
            'neg_count': neg_count,
            'abrupt_count': abrupt_count,
        })

        prev_cohesion = cohesion
        prev_dialogue = dial
        prev_sentiment = sent

    # Compute change magnitude (z-scores)
    if len(features) > 1:
        cohesion_vals = [1 - f['cohesion'] for f in features[1:]]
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
                z_coh = zscore(cohesion_vals, i-1)
                z_dial = zscore(dial_vals, i-1)
                z_sent = zscore(sent_vals, i-1)
                f['change_mag'] = 0.4 * z_coh + 0.3 * z_dial + 0.2 * z_sent + 0.1 * f['abrupt_count']

    return features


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
    print("COMPUTATIONAL TURNING POINT DETECTION - REAL RESULTS")
    print("=" * 80)

    all_results = []

    for story_id, config in stories.items():
        paras = clean_extract(doc, config['start'], config['end'], config['stops'])

        # Remove title
        if paras and config['title'].upper() in paras[0].upper():
            paras = paras[1:]

        features = extract_features(paras)
        n = len(features)
        gold_start, gold_end = config['gold_start'], config['gold_end']

        # Predictions
        # 1. End baseline
        pred_end = n

        # 2. Change magnitude
        change_scores = [(f['index'], f['change_mag']) for f in features]
        change_scores.sort(key=lambda x: x[1], reverse=True)
        pred_change = change_scores[0][0] if change_scores else n

        # 3. Smoothed change
        smoothed = []
        for i, f in enumerate(features):
            window = [features[j]['change_mag'] for j in range(max(0, i-1), min(n, i+2))]
            smoothed.append((f['index'], sum(window)/len(window)))
        smoothed.sort(key=lambda x: x[1], reverse=True)
        pred_smooth = smoothed[0][0] if smoothed else n

        # Evaluation
        def is_hit(pred, gs, ge):
            return gs <= pred <= ge

        def distance(pred, gs, ge):
            if gs <= pred <= ge:
                return 0
            return min(abs(pred - gs), abs(pred - ge))

        hit_end = is_hit(pred_end, gold_start, gold_end)
        hit_change = is_hit(pred_change, gold_start, gold_end)
        hit_smooth = is_hit(pred_smooth, gold_start, gold_end)

        dist_end = distance(pred_end, gold_start, gold_end)
        dist_change = distance(pred_change, gold_start, gold_end)
        dist_smooth = distance(pred_smooth, gold_start, gold_end)

        print(f"\n{config['title']}")
        print(f"  Total paragraphs: {n}")
        print(f"  Gold span: {gold_start}-{gold_end} ({gold_start/n*100:.1f}%-{gold_end/n*100:.1f}%)")
        print(f"  End baseline: pred={pred_end}, hit={hit_end}, dist={dist_end}")
        print(f"  Change magnitude: pred={pred_change}, hit={hit_change}, dist={dist_change}")
        print(f"  Smoothed change: pred={pred_smooth}, hit={hit_smooth}, dist={dist_smooth}")
        print(f"  Top 5 change scores: {[(idx, round(sc,2)) for idx, sc in change_scores[:5]]}")

        all_results.append({
            'story': story_id,
            'title': config['title'],
            'n': n,
            'gold': (gold_start, gold_end),
            'end': (pred_end, hit_end, dist_end),
            'change': (pred_change, hit_change, dist_change),
            'smooth': (pred_smooth, hit_smooth, dist_smooth),
        })

    # Aggregate metrics
    print("\n\n" + "=" * 80)
    print("AGGREGATE EVALUATION METRICS")
    print("=" * 80)

    for method in ['end', 'change', 'smooth']:
        hits = sum(1 for r in all_results if r[method][1])
        total_dist = sum(r[method][2] for r in all_results)
        hit_rate = hits / len(all_results)
        avg_dist = total_dist / len(all_results)
        print(f"{method.upper():15} Hit@1: {hits}/{len(all_results)} ({hit_rate:.1%}), Avg distance: {avg_dist:.1f} paras")

    print("\n" + "=" * 80)
    print("RESULTS TABLE FOR PAPER")
    print("=" * 80)
    print(f"\n{'Story':<45} {'Gold':>12} {'End':>8} {'Change':>8} {'Smooth':>8}")
    print("-" * 90)

    for r in all_results:
        gold = f"{r['gold'][0]}-{r['gold'][1]}"
        end_mark = "*" if r['end'][1] else ""
        change_mark = "*" if r['change'][1] else ""
        smooth_mark = "*" if r['smooth'][1] else ""
        print(f"{r['title']:<45} {gold:>12} {r['end'][0]:>7}{end_mark} {r['change'][0]:>7}{change_mark} {r['smooth'][0]:>7}{smooth_mark}")

    print("\n* = hit (prediction within gold span)")

    doc.close()


if __name__ == '__main__':
    main()
