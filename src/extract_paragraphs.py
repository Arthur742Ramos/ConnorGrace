#!/usr/bin/env python3
"""
extract_paragraphs.py
Segment story texts into paragraphs and create offset mappings.

This script processes plain-text story files and creates:
1. A JSON file with paragraph texts and indices
2. A CSV file with character offsets for reproducibility

Usage:
    python extract_paragraphs.py --input story.txt --output paragraphs.json
    python extract_paragraphs.py --input_dir stories/ --output_dir output/

Author: Arthur F. Ramos
License: MIT
"""

import argparse
import json
import csv
import re
import os
from pathlib import Path
from typing import List, Dict, Tuple
from dataclasses import dataclass, asdict


@dataclass
class Paragraph:
    """Represents a single paragraph with metadata."""
    index: int
    text: str
    char_start: int
    char_end: int
    word_count: int
    sentence_count: int
    is_dialogue_heavy: bool


def count_sentences(text: str) -> int:
    """
    Count sentences using simple regex heuristics.

    Args:
        text: Paragraph text

    Returns:
        Estimated sentence count
    """
    # Match sentence-ending punctuation followed by space or end
    sentence_endings = re.findall(r'[.!?]+(?:\s|$)', text)
    return max(1, len(sentence_endings))


def calculate_dialogue_ratio(text: str) -> float:
    """
    Calculate the proportion of text inside quotation marks.

    Args:
        text: Paragraph text

    Returns:
        Ratio of characters inside quotes (0.0 to 1.0)
    """
    # Find all quoted content
    quotes = re.findall(r'"[^"]*"', text)
    quoted_chars = sum(len(q) for q in quotes)
    total_chars = len(text.strip())

    if total_chars == 0:
        return 0.0
    return quoted_chars / total_chars


def segment_into_paragraphs(text: str) -> List[Paragraph]:
    """
    Segment text into paragraphs based on blank lines.

    Paragraphs are defined as blocks of text separated by one or more
    blank lines (lines containing only whitespace).

    Args:
        text: Full story text

    Returns:
        List of Paragraph objects with indices starting at 1
    """
    paragraphs = []

    # Split on one or more blank lines
    # This handles various line ending styles (Unix, Windows)
    raw_paragraphs = re.split(r'\n\s*\n', text)

    current_pos = 0
    para_index = 1

    for raw_para in raw_paragraphs:
        # Clean up whitespace but preserve internal formatting
        cleaned = raw_para.strip()

        if not cleaned:
            continue

        # Find the actual position in the original text
        char_start = text.find(cleaned, current_pos)
        if char_start == -1:
            # Fallback: use cleaned version position
            char_start = current_pos
        char_end = char_start + len(cleaned)

        # Calculate metrics
        word_count = len(cleaned.split())
        sentence_count = count_sentences(cleaned)
        dialogue_ratio = calculate_dialogue_ratio(cleaned)
        is_dialogue_heavy = dialogue_ratio > 0.5

        para = Paragraph(
            index=para_index,
            text=cleaned,
            char_start=char_start,
            char_end=char_end,
            word_count=word_count,
            sentence_count=sentence_count,
            is_dialogue_heavy=is_dialogue_heavy
        )

        paragraphs.append(para)
        current_pos = char_end
        para_index += 1

    return paragraphs


def save_paragraphs_json(paragraphs: List[Paragraph],
                         output_path: str,
                         story_id: str,
                         include_text: bool = True) -> None:
    """
    Save paragraphs to JSON format.

    Args:
        paragraphs: List of Paragraph objects
        output_path: Path to output JSON file
        story_id: Identifier for the story
        include_text: Whether to include full paragraph text (set False for copyright)
    """
    data = {
        'story_id': story_id,
        'total_paragraphs': len(paragraphs),
        'paragraphs': []
    }

    for para in paragraphs:
        para_dict = asdict(para)
        if not include_text:
            # For copyright-safe distribution, omit full text
            para_dict['text'] = f"[Paragraph {para.index}: {para.word_count} words]"
        data['paragraphs'].append(para_dict)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(paragraphs)} paragraphs to {output_path}")


def save_offsets_csv(paragraphs: List[Paragraph],
                     output_path: str,
                     story_id: str) -> None:
    """
    Save paragraph character offsets to CSV for reproducibility.

    This allows others to align their copy of the text to our paragraph indices.

    Args:
        paragraphs: List of Paragraph objects
        output_path: Path to output CSV file
        story_id: Identifier for the story
    """
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'story_id', 'paragraph_index', 'char_start', 'char_end',
            'word_count', 'sentence_count', 'is_dialogue_heavy'
        ])

        for para in paragraphs:
            writer.writerow([
                story_id,
                para.index,
                para.char_start,
                para.char_end,
                para.word_count,
                para.sentence_count,
                1 if para.is_dialogue_heavy else 0
            ])

    print(f"Saved offsets to {output_path}")


def process_story(input_path: str,
                  output_dir: str,
                  story_id: str = None,
                  include_text: bool = True) -> List[Paragraph]:
    """
    Process a single story file.

    Args:
        input_path: Path to input text file
        output_dir: Directory for output files
        story_id: Identifier for the story (defaults to filename)
        include_text: Whether to include full text in output

    Returns:
        List of Paragraph objects
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if story_id is None:
        story_id = input_path.stem.lower().replace(' ', '_')

    # Read the text
    with open(input_path, 'r', encoding='utf-8') as f:
        text = f.read()

    # Segment into paragraphs
    paragraphs = segment_into_paragraphs(text)

    # Save outputs
    json_path = output_dir / f"{story_id}_paragraphs.json"
    csv_path = output_dir / f"{story_id}_offsets.csv"

    save_paragraphs_json(paragraphs, str(json_path), story_id, include_text)
    save_offsets_csv(paragraphs, str(csv_path), story_id)

    return paragraphs


def process_directory(input_dir: str,
                      output_dir: str,
                      include_text: bool = True) -> Dict[str, List[Paragraph]]:
    """
    Process all .txt files in a directory.

    Args:
        input_dir: Directory containing story text files
        output_dir: Directory for output files
        include_text: Whether to include full text in output

    Returns:
        Dictionary mapping story_id to list of paragraphs
    """
    input_dir = Path(input_dir)
    results = {}

    for txt_file in sorted(input_dir.glob('*.txt')):
        story_id = txt_file.stem.lower().replace(' ', '_')
        print(f"\nProcessing: {txt_file.name}")

        paragraphs = process_story(
            str(txt_file),
            output_dir,
            story_id,
            include_text
        )
        results[story_id] = paragraphs

    # Create combined offsets file
    combined_path = Path(output_dir) / "paragraph_offsets.csv"
    with open(combined_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'story_id', 'paragraph_index', 'char_start', 'char_end',
            'word_count', 'sentence_count', 'is_dialogue_heavy'
        ])

        for story_id, paragraphs in results.items():
            for para in paragraphs:
                writer.writerow([
                    story_id,
                    para.index,
                    para.char_start,
                    para.char_end,
                    para.word_count,
                    para.sentence_count,
                    1 if para.is_dialogue_heavy else 0
                ])

    print(f"\nCombined offsets saved to {combined_path}")
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Segment story texts into paragraphs with offset mappings"
    )

    parser.add_argument(
        '--input', '-i',
        help='Input text file (single story)'
    )
    parser.add_argument(
        '--input_dir', '-d',
        help='Input directory containing .txt files (batch processing)'
    )
    parser.add_argument(
        '--output', '-o',
        default='output',
        help='Output directory (default: output)'
    )
    parser.add_argument(
        '--story_id', '-s',
        help='Story identifier (default: derived from filename)'
    )
    parser.add_argument(
        '--no-text',
        action='store_true',
        help='Omit full text from output (copyright-safe mode)'
    )

    args = parser.parse_args()

    include_text = not args.no_text

    if args.input:
        process_story(args.input, args.output, args.story_id, include_text)
    elif args.input_dir:
        process_directory(args.input_dir, args.output, include_text)
    else:
        parser.print_help()
        print("\nError: Either --input or --input_dir is required")
        return 1

    return 0


if __name__ == '__main__':
    exit(main())
