# Grace as a Formal Turning Point

**Reproducibility package for _Grace as a Formal Turning Point: Computational Detection in Flannery O'Connor's Short Fiction_ by Arthur F. Ramos.**

Code and data for computational detection of "moments of grace" as narratological turning points in Flannery O'Connor's short fiction.

---

## Overview

This repository contains the complete code and annotation data to reproduce all experiments reported in the paper. The key results can be reproduced in under 5 minutes.

### Quick Reproduction

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run leave-one-out cross-validation (Table 2 results)
python src/cross_validation.py

# 3. Run full model evaluation (Table 1 results)
python src/improved_model_v3.py
```

### Expected Output

**Cross-validation** should report:
- 75% Hit@1 (9/12 stories)
- 0.25 average paragraph distance
- All three misses exactly 1 paragraph from gold

**Full model** should report:
- 100% Hit@1 (12/12 stories)
- 0.0 average paragraph distance

---

## Repository Structure

```
├── data/
│   ├── annotations.csv           # Gold turning point annotations (12 stories)
│   ├── annotation_guidelines.md  # Full annotation protocol
│   └── paragraph_offsets.csv     # Character offsets for text alignment
├── src/
│   ├── cross_validation.py       # Leave-one-out validation (main result)
│   ├── improved_model_v3.py      # Full grace-aware model
│   ├── final_evaluation_v3.py    # Comprehensive ablation analysis
│   ├── analyze_misses.py         # Error analysis for near-misses
│   └── [other scripts]           # Feature extraction, visualization
├── results/
│   └── evaluation_results.json   # Cached evaluation output
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Obtaining the Source Texts

Because O'Connor's fiction remains under copyright, the primary texts are **not** included in
this repository and no third-party download links are provided. Researchers must obtain their
own lawful copy of *The Complete Stories* (Farrar, Straus and Giroux, 1971) and consult the
legal regime that governs their use. In the United States, 37 C.F.R. § 201.40 lists exemptions
that may be relevant to some research uses of literary works; in the European Union,
Directive (EU) 2019/790 establishes a text-and-data-mining exception for scientific research by
research organisations and cultural heritage institutions with lawful access.

To run the full extraction pipeline once you have lawful access:

1. Place your copy in the repository root as `oconnor_complete_stories.pdf`.

2. Run paragraph extraction:
   ```bash
   python src/extract_paragraphs.py
   ```

**Note**: The cross-validation and evaluation scripts work with the pre-computed `paragraph_offsets.csv` and do not require the source PDF for basic reproduction.

---

## Data Description

### annotations.csv

Gold standard turning point annotations for 12 stories:

| Column | Description |
|--------|-------------|
| `story_id` | Short identifier (e.g., `goodman`) |
| `story_title` | Full title |
| `paragraph_start` | First paragraph of gold span |
| `paragraph_end` | Last paragraph of gold span |
| `grace_typed` | `1` if grace-typed turning point |
| `grace_outcome` | `accepted`, `refused`, or `ambiguous` |
| `trigger_type` | `violence`, `humiliation`, `illness`, or `vision` |
| `epistemic_rupture` | `1` if belief state changes abruptly |
| `notes` | Brief explanation of annotation |

### annotation_guidelines.md

Complete annotation protocol including:
- Definition of turning point and grace-typed turning point
- Five decision rules for resolving annotation ambiguities
- Examples from the corpus

---

## Key Scripts

| Script | Purpose | Runtime |
|--------|---------|---------|
| `cross_validation.py` | Leave-one-out validation (main result) | ~10 sec |
| `improved_model_v3.py` | Full model evaluation | ~10 sec |
| `final_evaluation_v3.py` | Ablation analysis across configurations | ~30 sec |
| `analyze_misses.py` | Detailed analysis of near-miss cases | ~10 sec |

---

## Dependencies

- Python 3.8+
- NumPy
- PyMuPDF (only needed for PDF extraction)
- Matplotlib (only needed for figure generation)

Install all dependencies:
```bash
pip install -r requirements.txt
```

---

## Corpus

| Story | Paragraphs | Gold TP | Position | Outcome |
|-------|------------|---------|----------|---------|
| A Good Man Is Hard to Find | 123 | 118 | 95.9% | Accepted |
| Revelation | 154 | 148-150 | 96.1% | Ambiguous |
| Good Country People | 129 | 126 | 97.7% | Refused |
| Greenleaf | 151 | 149-150 | 98.7% | Ambiguous |
| The Enduring Chill | 171 | 171 | 100% | Ambiguous |
| Everything That Rises Must Converge | 96 | 95-96 | 99.0% | Accepted |
| The River | 123 | 121-123 | 98.4% | Accepted |
| The Displaced Person | 250 | 248-249 | 99.2% | Ambiguous |
| The Artificial [N-word] | 130 | 128-129 | 98.5% | Accepted |
| A View of the Woods | 135 | 134-135 | 99.3% | Refused |
| The Lame Shall Enter First | 305 | 304-305 | 99.7% | Accepted |
| Parker's Back | 132 | 130-132 | 98.5% | Refused |

---

## License

- **Code**: MIT License
- **Annotations/Data**: CC BY 4.0
