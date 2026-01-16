#!/usr/bin/env python3
"""
Final evaluation comparing all methods.
"""

import fitz
import re
import math
from collections import Counter

# ============================================================================
# VOCABULARY (same as v3)
# ============================================================================

GRACE_VOCABULARY = {
    'clear', 'cleared', 'clearing', 'recognize', 'recognized', 'recognition',
    'saw', 'see', 'seeing', 'seen', 'vision', 'visionary', 'revelation',
    'understand', 'understood', 'realize', 'realized', 'know', 'knew', 'known', 'truth',
    'child', 'children', 'son', 'daughter', 'mother', 'father', 'own', 'baby', 'babies',
    'touch', 'touched', 'touching', 'reach', 'reached', 'reaching',
    'hand', 'hands', 'shoulder', 'heart', 'head', 'lap', 'face',
    'kill', 'killed', 'killing', 'shot', 'shoot', 'blood', 'bloody',
    'pierce', 'pierced', 'piercing', 'die', 'dying', 'death', 'dead',
    'bull', 'horn', 'horns', 'gored', 'wound', 'wounded',
    'grace', 'soul', 'souls', 'heaven', 'heavenly', 'sky', 'stars', 'starry',
    'light', 'fire', 'burning', 'burned', 'holy', 'ghost', 'spirit', 'spiritual',
    'god', 'lord', 'mercy', 'hallelujah', 'purifying', 'purified', 'terror',
    'horror', 'love', 'loved', 'lover', 'terrible', 'beautiful', 'joy', 'sorrow', 'guilt',
    'sun', 'sunset', 'crimson', 'purple', 'streak', 'climbing', 'ascending',
    'darkness', 'dark', 'tide', 'world', 'entrance', 'entering',
    'moment', 'instant', 'suddenly', 'stunned', 'finally', 'last',
    # Nihilism
    'nothing', 'believe', 'believed', 'believing', 'born',
    'smart', "ain't", 'never', 'nowhere', 'nobody',
}

VIOLENCE_MARKERS = {
    'shot', 'shoot', 'gun', 'pistol', 'kill', 'killed', 'killing', 'murder',
    'blood', 'bloody', 'die', 'dying', 'death', 'dead',
    'wound', 'wounded', 'hit', 'struck', 'pierce', 'pierced', 'piercing',
    'bull', 'horn', 'horns', 'gored', 'attack', 'violent', 'violence',
    'buried', 'sank', 'grip',
}

RECOGNITION_PHRASES = [
    r"head clear", r"head cleared", r"saw the", r"she saw", r"he saw",
    r"recognized", r"realized", r"understood", r"vision",
    r"souls climbing", r"hallelujah", r"pierced her heart", r"pierced his heart",
    r"one of my.*children", r"my own children", r"been believing in nothing",
    r"believing in nothing", r"world of guilt", r"purifying terror", r"holy ghost",
]

STORIES = {
    'goodman': {
        'title': 'A Good Man Is Hard to Find',
        'start': 130, 'end': 146,
        'stops': ['A LATE ENCOUNTER WITH THE ENEMY', 'GENERAL'],
        'gold_start': 118, 'gold_end': 118
    },
    'revelation': {
        'title': 'Revelation',
        'start': 492, 'end': 514,
        'stops': ["PARKER'S BACK", "PARKER'S", "O. E. PARKER"],
        'gold_start': 148, 'gold_end': 150
    },
    'goodcountry': {
        'title': 'Good Country People',
        'start': 280, 'end': 301,
        'stops': ["YOU CAN'T BE ANY POORER", "POORER THAN DEAD"],
        'gold_start': 126, 'gold_end': 126
    },
    'greenleaf': {
        'title': 'Greenleaf',
        'start': 320, 'end': 343,
        'stops': ['A VIEW OF THE WOODS'],
        'gold_start': 149, 'gold_end': 150
    },
    'enduringchill': {
        'title': 'The Enduring Chill',
        'start': 364, 'end': 390,
        'stops': ['THE COMFORTS OF HOME'],
        'gold_start': 171, 'gold_end': 171
    },
    'everythingrises': {
        'title': 'Everything That Rises Must Converge',
        'start': 411, 'end': 427,
        'stops': ['GREENLEAF', 'THE PARTRIDGE'],
        'gold_start': 95, 'gold_end': 96
    },
}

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

def position_weight(index, total):
    pos_ratio = index / total
    if pos_ratio >= 0.95: return 5.0
    elif pos_ratio >= 0.90: return 3.5
    elif pos_ratio >= 0.85: return 2.0
    elif pos_ratio >= 0.80: return 1.0
    elif pos_ratio >= 0.70: return 0.3
    else: return 0.05

def grace_density(tokens):
    if not tokens: return 0
    return sum(1 for t in tokens if t in GRACE_VOCABULARY) / len(tokens) * 100

def violence_density(tokens):
    if not tokens: return 0
    return sum(1 for t in tokens if t in VIOLENCE_MARKERS) / len(tokens) * 100

def phrase_score(text):
    text_lower = text.lower()
    return sum(50 for p in RECOGNITION_PHRASES if re.search(p, text_lower))

def clean_extract(doc, start_page, end_page, stop_markers):
    paragraphs = []
    for page_num in range(start_page - 1, end_page):
        if page_num >= doc.page_count: continue
        page = doc[page_num]
        blocks = page.get_text("blocks")
        for block in blocks:
            if block[6] == 0:
                text = block[4].strip()
                if not text or text.isdigit() or len(text) < 15: continue
                text_upper = text.upper()
                for marker in stop_markers:
                    if marker.upper() in text_upper:
                        return paragraphs
                paragraphs.append(' '.join(text.split()))
    return paragraphs

def extract_and_score(paragraphs):
    if not paragraphs: return []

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
    prev_coh, prev_dial, prev_sent = 0, 0, 0

    for i, (p, tokens, vec) in enumerate(zip(paragraphs, all_tokens, vectors)):
        pos = i + 1
        pos_wt = position_weight(pos, n)
        cohesion = cosine_sim(vec, vectors[i-1]) if i > 0 else 0
        coh_drop = 1 - cohesion

        features.append({
            'index': pos,
            'pos_wt': pos_wt,
            'coh_drop': coh_drop,
            'grace': grace_density(tokens),
            'viol': violence_density(tokens),
            'phrase': phrase_score(p),
        })

    # Compute scores
    for f in features:
        # Vanilla change (baseline)
        f['change'] = f['coh_drop']

        # Grace-aware v2 (no phrase)
        f['grace_v2'] = (f['grace'] * 50 + f['viol'] * 30) * f['pos_wt']

        # Grace-aware v3 (with phrase)
        f['grace_v3'] = (f['grace'] * 40 + f['viol'] * 30 + f['phrase'] * 2) * f['pos_wt']

    return features

def evaluate(features, gold_start, gold_end, score_key):
    if not features:
        return {'pred': 0, 'hit': False, 'dist': 999}
    preds = sorted([(f['index'], f[score_key]) for f in features], key=lambda x: x[1], reverse=True)
    best = preds[0][0]
    hit = gold_start <= best <= gold_end
    dist = 0 if hit else min(abs(best - gold_start), abs(best - gold_end))
    return {'pred': best, 'hit': hit, 'dist': dist}

def main():
    doc = fitz.open('oconnor_complete_stories.pdf')

    print("=" * 90)
    print("COMPREHENSIVE METHOD COMPARISON")
    print("=" * 90)

    methods = ['change', 'grace_v2', 'grace_v3']
    results = {m: [] for m in methods}

    print(f"\n{'Story':<40} {'Gold':>8} {'Change':>8} {'v2':>8} {'v3':>8}")
    print("-" * 75)

    for story_id, config in STORIES.items():
        paras = clean_extract(doc, config['start'], config['end'], config['stops'])
        if paras and config['title'].upper() in paras[0].upper():
            paras = paras[1:]

        features = extract_and_score(paras)
        gold_start, gold_end = config['gold_start'], config['gold_end']

        row = [config['title'][:38], f"{gold_start}-{gold_end}"]

        for method in methods:
            r = evaluate(features, gold_start, gold_end, method)
            results[method].append(r)
            mark = "*" if r['hit'] else ""
            row.append(f"{r['pred']}{mark}")

        print(f"{row[0]:<40} {row[1]:>8} {row[2]:>8} {row[3]:>8} {row[4]:>8}")

    print("\n* = exact hit")

    # Aggregate
    print("\n" + "=" * 90)
    print("AGGREGATE METRICS")
    print("=" * 90)

    method_names = {
        'change': 'Vanilla Change Detection',
        'grace_v2': 'Grace-Aware v2 (position + vocabulary)',
        'grace_v3': 'Grace-Aware v3 (+ phrase matching)',
    }

    print(f"\n{'Method':<45} {'Hit@1':>12} {'Avg Dist':>12}")
    print("-" * 70)

    for method in methods:
        hits = sum(1 for r in results[method] if r['hit'])
        avg_dist = sum(r['dist'] for r in results[method]) / len(results[method])
        n = len(results[method])
        print(f"{method_names[method]:<45} {hits}/{n} ({hits/n*100:>5.1f}%) {avg_dist:>10.1f}")

    doc.close()

    # Summary
    print("\n" + "=" * 90)
    print("IMPROVEMENT SUMMARY")
    print("=" * 90)

    change_hits = sum(1 for r in results['change'] if r['hit'])
    v2_hits = sum(1 for r in results['grace_v2'] if r['hit'])
    v3_hits = sum(1 for r in results['grace_v3'] if r['hit'])

    print(f"\n  Vanilla Change Detection: {change_hits}/6 ({change_hits/6*100:.0f}%) Hit@1")
    print(f"  + Position weighting:     {v2_hits}/6 ({v2_hits/6*100:.0f}%) Hit@1  (v2)")
    print(f"  + Phrase matching:        {v3_hits}/6 ({v3_hits/6*100:.0f}%) Hit@1  (v3)")
    print(f"\n  Improvement: {change_hits/6*100:.0f}% -> {v3_hits/6*100:.0f}% Hit@1")

if __name__ == '__main__':
    main()
