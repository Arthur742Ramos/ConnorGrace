#!/usr/bin/env python3
"""
Analyze near-misses to understand what features we're missing.
"""

import fitz
import re
from collections import Counter

def tokenize(text):
    return re.findall(r"\b[\w']+\b", text.lower())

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

# Stories we missed
MISSES = {
    'revelation': {
        'title': 'Revelation',
        'start': 492, 'end': 514,
        'stops': ["PARKER'S BACK", "O.E."],
        'gold': (148, 150),
        'pred': 151,
    },
    'goodcountry': {
        'title': 'Good Country People',
        'start': 280, 'end': 301,
        'stops': ["YOU CAN'T BE", "FRANCIS MARION"],
        'gold': (126, 126),
        'pred': 130,
    },
    'greenleaf': {
        'title': 'Greenleaf',
        'start': 320, 'end': 343,
        'stops': ['A VIEW OF THE WOODS', 'MARY FORTUNE'],
        'gold': (149, 150),
        'pred': 151,
    },
}

def main():
    doc = fitz.open('oconnor_complete_stories.pdf')

    for story_id, config in MISSES.items():
        paras = clean_extract(doc, config['start'], config['end'], config['stops'])
        if paras and config['title'].upper() in paras[0].upper():
            paras = paras[1:]

        gold_start, gold_end = config['gold']
        pred = config['pred']

        print("=" * 90)
        print(f"{config['title']}")
        print(f"Gold: {gold_start}-{gold_end}, Predicted: {pred}")
        print("=" * 90)

        # Show gold paragraphs
        print(f"\n--- GOLD PARAGRAPH(S) {gold_start}-{gold_end} ---")
        for i in range(gold_start, gold_end + 1):
            if i <= len(paras):
                p = paras[i - 1]
                tokens = tokenize(p)
                print(f"\nPara {i} ({len(tokens)} words):")
                print(p[:500])
                if len(p) > 500:
                    print("...")
                print(f"\nKey tokens: {[t for t in tokens if len(t) > 4][:20]}")

        # Show predicted paragraph
        print(f"\n--- PREDICTED PARAGRAPH {pred} ---")
        if pred <= len(paras):
            p = paras[pred - 1]
            tokens = tokenize(p)
            print(f"\nPara {pred} ({len(tokens)} words):")
            print(p[:500])
            if len(p) > 500:
                print("...")
            print(f"\nKey tokens: {[t for t in tokens if len(t) > 4][:20]}")

        # Compare vocabulary
        print(f"\n--- VOCABULARY COMPARISON ---")
        gold_tokens = []
        for i in range(gold_start, gold_end + 1):
            if i <= len(paras):
                gold_tokens.extend(tokenize(paras[i - 1]))

        pred_tokens = tokenize(paras[pred - 1]) if pred <= len(paras) else []

        gold_set = set(gold_tokens)
        pred_set = set(pred_tokens)

        only_gold = gold_set - pred_set
        only_pred = pred_set - gold_set

        print(f"Unique to gold: {[t for t in only_gold if len(t) > 4][:15]}")
        print(f"Unique to pred: {[t for t in only_pred if len(t) > 4][:15]}")

        print("\n")

    doc.close()

if __name__ == '__main__':
    main()
