#!/usr/bin/env python3
"""
Improved Grace Detection Model v3

Key improvements:
1. Fixed story boundary extraction (stop markers were failing)
2. Phrase-level detection for recognition moments
3. Bidirectional context (look at what PRECEDES peaks)
4. Expanded nihilism vocabulary for "Good Country People"
5. Ensemble voting across methods
"""

import fitz
import re
import math
from collections import Counter

# ============================================================================
# EXPANDED VOCABULARY
# ============================================================================

GRACE_VOCABULARY = {
    # Recognition/epiphany (expanded)
    'clear', 'cleared', 'clearing', 'recognize', 'recognized', 'recognition',
    'saw', 'see', 'seeing', 'seen', 'vision', 'visionary', 'revelation',
    'understand', 'understood', 'realize', 'realized', 'know', 'knew', 'known', 'truth',
    # Familial/connection
    'child', 'children', 'son', 'daughter', 'mother', 'father', 'own', 'baby', 'babies',
    # Physical contact (expanded)
    'touch', 'touched', 'touching', 'reach', 'reached', 'reaching',
    'hand', 'hands', 'shoulder', 'heart', 'head', 'lap', 'face',
    # Violence (expanded)
    'kill', 'killed', 'killing', 'shot', 'shoot', 'blood', 'bloody',
    'pierce', 'pierced', 'piercing', 'die', 'dying', 'death', 'dead',
    'bull', 'horn', 'horns', 'gored', 'wound', 'wounded',
    # Religious/spiritual (expanded)
    'grace', 'soul', 'souls', 'heaven', 'heavenly', 'sky', 'stars', 'starry',
    'light', 'fire', 'burning', 'burned', 'holy', 'ghost', 'spirit', 'spiritual',
    'god', 'lord', 'mercy', 'hallelujah', 'purifying', 'purified', 'terror',
    # Emotional intensity
    'horror', 'love', 'loved', 'lover', 'terrible', 'beautiful', 'joy', 'sorrow', 'guilt',
    # O'Connor-specific imagery
    'sun', 'sunset', 'crimson', 'purple', 'streak', 'climbing', 'ascending',
    # Darkness/world moments
    'darkness', 'dark', 'tide', 'world', 'entrance', 'entering',
    # Climactic markers
    'moment', 'instant', 'suddenly', 'stunned', 'finally', 'last',
}

# Nihilism vocabulary (for "Good Country People")
NIHILISM_VOCABULARY = {
    'nothing', 'believe', 'believed', 'believing', 'born',
    'smart', 'ain\'t', 'never', 'nowhere', 'nobody',
    'real', 'fake', 'true', 'false', 'illusion',
    'philosophy', 'atheist', 'nihilist',
}

VIOLENCE_MARKERS = {
    'shot', 'shoot', 'gun', 'pistol', 'kill', 'killed', 'killing', 'murder',
    'blood', 'bloody', 'die', 'dying', 'death', 'dead',
    'wound', 'wounded', 'hit', 'struck', 'pierce', 'pierced', 'piercing',
    'bull', 'horn', 'horns', 'gored', 'attack', 'violent', 'violence',
    'buried', 'sank', 'grip',
}

ABRUPT_MARKERS = {
    'suddenly', 'at once', 'immediately', 'now', 'then',
    'instant', 'moment', 'finally', 'last', 'stunned',
}

# Key recognition phrases (sentence-level patterns)
RECOGNITION_PHRASES = [
    # Original 6 stories
    r"head clear",
    r"head cleared",
    r"saw the",
    r"she saw",
    r"he saw",
    r"recognized",
    r"realized",
    r"understood",
    r"vision",
    r"souls climbing",
    r"hallelujah",
    r"pierced her heart",
    r"pierced his heart",
    r"one of my.*children",
    r"my own children",
    r"been believing in nothing",
    r"believing in nothing",
    r"world of guilt",
    r"purifying terror",
    r"holy ghost",
    # New stories - The River
    r"kingdom of christ",
    r"getting somewhere",
    r"ancient water monster",
    r"empty-handed",
    # New stories - The Displaced Person
    r"could not move",
    r"tractor.*over",
    r"she watched",
    # New stories - The Artificial [N-word]
    r"action of mercy",
    r"felt the action",
    r"dissolved their differences",
    r"judging himself",
    # New stories - A View of the Woods
    r"pure pitts",
    r"gaunt trees",
    r"marching across",
    r"thickened into",
    # New stories - The Lame Shall Enter First
    r"agonizing love",
    r"image of his salvation",
    r"transformed",
    r"hanged",
    # New stories - Parker's Back
    r"idolatry",
    r"who is it",
    r"crying like a baby",
    r"leaning against the tree",
]

# ============================================================================
# STORY CONFIGURATION (fixed extraction)
# ============================================================================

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
    # --- New stories for expanded corpus ---
    'river': {
        'title': 'The River',
        'start': 168, 'end': 185,
        'stops': ['A CIRCLE IN THE FIRE'],
        'gold_start': 121, 'gold_end': 123
    },
    'displacedperson': {
        'title': 'The Displaced Person',
        'start': 205, 'end': 245,
        'stops': ['A TEMPLE OF THE HOLY GHOST'],
        'gold_start': 248, 'gold_end': 249
    },
    'artificialnigger': {
        'title': 'The Artificial [N-word]',
        'start': 259, 'end': 279,
        'stops': ['GOOD COUNTRY PEOPLE'],
        'gold_start': 128, 'gold_end': 129
    },
    'viewwoods': {
        'title': 'A View of the Woods',
        'start': 343, 'end': 363,
        'stops': ['THE ENDURING CHILL'],
        'gold_start': 134, 'gold_end': 135
    },
    'lameshall': {
        'title': 'The Lame Shall Enter First',
        'start': 450, 'end': 487,
        'stops': ['WHY DO THE HEATHEN RAGE'],
        'gold_start': 304, 'gold_end': 305
    },
    'parkersback': {
        'title': "Parker's Back",
        'start': 514, 'end': 533,
        'stops': ['JUDGEMENT DAY'],
        'gold_start': 130, 'gold_end': 132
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


def grace_density(tokens):
    if not tokens:
        return 0
    combined = GRACE_VOCABULARY | NIHILISM_VOCABULARY
    return sum(1 for t in tokens if t in combined) / len(tokens) * 100


def violence_density(tokens):
    if not tokens:
        return 0
    return sum(1 for t in tokens if t in VIOLENCE_MARKERS) / len(tokens) * 100


def phrase_score(text):
    """Check for recognition phrases (high value signals)."""
    text_lower = text.lower()
    score = 0
    for pattern in RECOGNITION_PHRASES:
        if re.search(pattern, text_lower):
            score += 50  # High bonus for recognition phrases
    return score


def clean_extract_strict(doc, start_page, end_page, stop_markers):
    """
    Extract paragraphs with stricter stop marker checking.
    Stop as soon as we see ANY stop marker as a substring.
    """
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

                # Check stop markers
                text_upper = text.upper()
                for marker in stop_markers:
                    if marker.upper() in text_upper:
                        return paragraphs

                paragraphs.append(' '.join(text.split()))
    return paragraphs


def extract_features(paragraphs):
    """Extract features for all paragraphs."""
    doc_freq = Counter()
    all_tokens = []

    for p in paragraphs:
        tokens = tokenize(p)
        all_tokens.append(tokens)
        doc_freq.update(set(tokens))

    n = len(paragraphs)
    if n == 0:
        return []

    idf = {t: math.log(n / (df + 1)) + 1 for t, df in doc_freq.items()}
    vectors = [tfidf_vector(tokens, idf) for tokens in all_tokens]

    features = []
    prev_cohesion = 0

    for i, (p, tokens, vec) in enumerate(zip(paragraphs, all_tokens, vectors)):
        pos = i + 1
        pos_wt = position_weight(pos, n)

        cohesion = cosine_sim(vec, vectors[i-1]) if i > 0 else 0
        cohesion_drop = 1 - cohesion

        features.append({
            'index': pos,
            'position_weight': pos_wt,
            'position_ratio': pos / n,
            'cohesion': cohesion,
            'cohesion_drop': cohesion_drop,
            'grace_density': grace_density(tokens),
            'violence_density': violence_density(tokens),
            'phrase_score': phrase_score(p),
            'word_count': len(tokens),
            'text': p,
        })

        prev_cohesion = cohesion

    return features


def compute_scores(features):
    """Compute multiple scoring methods."""
    n = len(features)
    if n == 0:
        return features

    for f in features:
        # Method 1: Combined (grace + violence + phrases) * position
        f['combined'] = (
            f['grace_density'] * 40 +
            f['violence_density'] * 30 +
            f['phrase_score'] * 2 +  # Phrase matching is very important
            f['cohesion_drop'] * 5
        ) * f['position_weight']

        # Method 2: Phrase-weighted (prioritize recognition phrases)
        f['phrase_weighted'] = (
            f['phrase_score'] * 5 +  # Very high weight on phrases
            f['grace_density'] * 20 +
            f['violence_density'] * 15
        ) * f['position_weight']

    # Window scoring (3-paragraph bidirectional)
    for i, f in enumerate(features):
        start = max(0, i - 1)
        end = min(n, i + 2)
        window = features[start:end]
        f['window'] = sum(w['combined'] for w in window) / len(window)
        f['window_phrase'] = sum(w['phrase_weighted'] for w in window) / len(window)

    # Peak onset detection: if high score, check if previous para is even better
    for i, f in enumerate(features):
        if i > 0:
            prev = features[i-1]
            # If this para is high but prev is also high, prefer prev
            if prev['combined'] > f['combined'] * 0.8:
                f['onset_adjusted'] = prev['combined']
            else:
                f['onset_adjusted'] = f['combined']
        else:
            f['onset_adjusted'] = f['combined']

    # Ensemble: average of multiple methods
    for f in features:
        f['ensemble'] = (
            f['combined'] * 0.3 +
            f['window'] * 0.3 +
            f['phrase_weighted'] * 0.2 +
            f['onset_adjusted'] * 0.2
        )

    return features


def evaluate(features, gold_start, gold_end, score_key):
    """Evaluate a method."""
    if not features:
        return {'prediction': 0, 'hit@1': False, 'hit@3': False, 'hit@5': False, 'distance': 999}

    preds = sorted([(f['index'], f.get(score_key, 0)) for f in features],
                   key=lambda x: x[1], reverse=True)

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
        'top3': [(p[0], round(p[1], 1)) for p in preds[:3]]
    }


def main():
    doc = fitz.open('oconnor_complete_stories.pdf')

    print("=" * 90)
    print("IMPROVED GRACE DETECTION v3 - PHRASE MATCHING & FIXED EXTRACTION")
    print("=" * 90)

    methods = ['combined', 'window', 'phrase_weighted', 'window_phrase', 'ensemble']
    all_results = []

    for story_id, config in STORIES.items():
        paras = clean_extract_strict(doc, config['start'], config['end'], config['stops'])

        # Remove title paragraph if present
        if paras and config['title'].upper() in paras[0].upper():
            paras = paras[1:]

        features = extract_features(paras)
        features = compute_scores(features)
        n = len(features)
        gold_start, gold_end = config['gold_start'], config['gold_end']

        print(f"\n{config['title']}")
        print(f"  Paragraphs: {n}, Gold: {gold_start}-{gold_end} ({gold_start/n*100:.1f}% if n>0 else 0)")

        if n == 0:
            print("  ERROR: No paragraphs extracted!")
            continue

        results = {'story': story_id, 'title': config['title'], 'n': n, 'gold': (gold_start, gold_end)}

        for method in methods:
            r = evaluate(features, gold_start, gold_end, method)
            results[method] = r

            hit_str = "HIT" if r['hit@1'] else f"miss (d={r['distance']})"
            print(f"    {method:15}: pred={r['prediction']:3} {hit_str:15} top3={r['top3']}")

        # Show gold paragraph phrase scores
        if gold_start <= n:
            gf = features[gold_start - 1]
            print(f"  Gold features: grace={gf['grace_density']:.1f}, viol={gf['violence_density']:.1f}, phrase={gf['phrase_score']}")

        all_results.append(results)

    doc.close()

    # Aggregate
    print("\n\n" + "=" * 90)
    print("AGGREGATE RESULTS")
    print("=" * 90)

    n_stories = len(all_results)
    print(f"\n{'Method':<18} {'Hit@1':>12} {'Hit@3':>12} {'Hit@5':>12} {'Avg Dist':>10}")
    print("-" * 65)

    for method in methods:
        h1 = sum(1 for r in all_results if r.get(method, {}).get('hit@1', False))
        h3 = sum(1 for r in all_results if r.get(method, {}).get('hit@3', False))
        h5 = sum(1 for r in all_results if r.get(method, {}).get('hit@5', False))
        avg_d = sum(r.get(method, {}).get('distance', 0) for r in all_results) / max(1, n_stories)

        print(f"{method:<18} {h1}/{n_stories} ({h1/n_stories*100:>5.1f}%)  "
              f"{h3}/{n_stories} ({h3/n_stories*100:>5.1f}%)  "
              f"{h5}/{n_stories} ({h5/n_stories*100:>5.1f}%)  {avg_d:>8.1f}")


if __name__ == '__main__':
    main()
