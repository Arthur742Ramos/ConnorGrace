# Annotation Guidelines: Grace-Typed Turning Points in Flannery O'Connor's Short Fiction

**Version 1.0 | January 2026**

## 1. Overview

This document provides guidelines for annotating turning points in Flannery O'Connor's short stories, with particular attention to "grace-typed" turning points. The annotation protocol supports computational detection and interpretive analysis of structurally privileged narrative moments.

## 2. Theoretical Framework

### 2.1 Turning Point (TP)
A **turning point** is a discourse span whose removal or displacement would change the story's downstream trajectory in a way readers recognize as "a different story." Following Ouyang and McKeown (2015), we treat turning points as high-leverage nuclei that restructure narrative possibility.

### 2.2 Grace-Typed Turning Point (GTP)
A **grace-typed turning point** is a TP that exhibits two components:

1. **Epistemic rupture**: A sudden clearing, reversal, or collapse of self-deception where the focal character's belief state B_i differs markedly from B_{i-1}
2. **Action-alternative**: A meaningful choice becomes visible where the action state A_i differs from A_{i-1}

This definition operationalizes O'Connor's concept of grace as "the action of grace in territory largely held by the devil" (O'Connor, 1969, p. 118).

### 2.3 Primary Nucleus
The **primary nucleus** is the single most structurally privileged turning point in the story—what O'Connor describes as the "gesture" that is "totally right and totally unexpected" and indicates where the story's "real heart" lies (O'Connor, 1969, p. 111).

## 3. Unit of Annotation

Annotate at the **paragraph level**. Paragraphs provide:
- Stability across editions
- Interpretability for close reading
- Ease of computational indexing

Index paragraphs sequentially from 1 to N for each story.

## 4. Annotation Categories

### 4.1 Required Annotations

| Field | Description | Values |
|-------|-------------|--------|
| `story_id` | Unique story identifier | e.g., `goodman`, `revelation` |
| `story_title` | Full title | e.g., "A Good Man Is Hard to Find" |
| `edition` | Source edition used | e.g., "Complete Stories (FSG, 1971)" |
| `paragraph_start` | First paragraph of span | Integer (1-indexed) |
| `paragraph_end` | Last paragraph of span | Integer (1-indexed) |
| `span_type` | Hierarchy of turning point | `primary` / `secondary` |
| `grace_typed` | Is this a grace-typed TP? | `1` (yes) / `0` (no) |
| `grace_outcome` | Character response to grace | `accepted` / `refused` / `ambiguous` / `na` |
| `trigger_type` | What initiates the turn | `violence` / `humiliation` / `illness` / `vision` / `other` |
| `epistemic_rupture` | Does belief state change? | `1` (yes) / `0` (no) |
| `notes` | 1-2 sentence explanation | Free text |

### 4.2 Optional Annotations

| Field | Description | Values |
|-------|-------------|--------|
| `confidence` | Annotator confidence | `high` / `medium` / `low` |
| `dialogue_heavy` | >50% of span is dialogue | `1` / `0` |
| `violence_present` | Physical violence in span | `1` / `0` |

## 5. Decision Rules

Apply these rules in order to ensure consistency:

### Rule 1: Leverage Test
**If you remove the candidate span, does the later part of the story lose its logic or moral trajectory?**
- If YES: the span is a candidate turning point
- If NO: the span is not a turning point (may be exposition, local conflict, etc.)

### Rule 2: Discontinuity Preference
**Prefer spans where perception/belief shifts abruptly.**
- Look for: sudden clarity, reversal, recognition, vision
- Avoid: gradual transitions spread across many paragraphs

### Rule 3: Choice Visibility (for GTP)
**A grace-typed turning point must expose an action-alternative.**
- The focal character must face a meaningful choice
- The choice may be: gesture, refusal, recoil, confession, acceptance
- If no choice is visible, mark `grace_typed = 0`

### Rule 4: Minimal Span
**Use the smallest span that contains the decisive transition.**
- Typical: 1 paragraph
- Maximum: 3 consecutive paragraphs
- If transition requires > 3 paragraphs, reconsider whether you have identified the nucleus

### Rule 5: Shock vs. Turn Distinction
**Do not confuse violent or shocking content with structural turning.**
- Violence may *trigger* a turn but is not itself the turn
- The turning point is the structural pivot (epistemic/action shift)
- The "gory detail" is often adjacent to, not identical with, the nucleus

## 6. Story-Specific Guidance

### 6.1 "A Good Man Is Hard to Find"
- Primary TP: The grandmother's final gesture toward The Misfit
- Trigger type: violence (shooting of family)
- Grace outcome: accepted (brief recognition before death)
- Key indicator: O'Connor's own commentary identifies the "gesture" as the story's heart

### 6.2 "Revelation"
- Primary TP: Mrs. Turpin's vision at the pig parlor
- Trigger type: vision (hallucination/revelation)
- Grace outcome: ambiguous (recognition of hierarchy, but uncertain acceptance)
- Key indicator: Clean structural arc from insult to vision

### 6.3 "Good Country People"
- Primary TP: Hulga's confrontation with Pointer in the barn loft
- Trigger type: humiliation (theft of leg, exposure of nihilism)
- Grace outcome: refused/ambiguous (story ends in shock without clear acceptance)

### 6.4 "Greenleaf"
- Primary TP: Mrs. May's death by bull
- Trigger type: violence (goring)
- Grace outcome: ambiguous (death as embrace or destruction)

### 6.5 "The Enduring Chill"
- Primary TP: Asbury's recognition that he will not die
- Trigger type: illness (fever, diagnosis)
- Grace outcome: ambiguous (forced confrontation with continued existence)

### 6.6 "Everything That Rises Must Converge"
- Primary TP: Julian's recognition after his mother's collapse
- Trigger type: humiliation/illness (stroke)
- Grace outcome: accepted (Julian's "entry into the world of guilt and sorrow")

## 7. Inter-Annotator Agreement Protocol

### 7.1 Training Phase
1. Both annotators read all stories independently
2. Both annotators study these guidelines
3. Both annotators independently annotate 1 pilot story (not in final corpus)
4. Discuss disagreements and clarify rules

### 7.2 Annotation Phase
1. Annotate stories independently
2. No discussion during annotation
3. Record confidence levels

### 7.3 Agreement Metrics
Report:
- **Exact span match**: paragraph_start AND paragraph_end match exactly
- **Relaxed span match**: spans overlap OR are within +/- 1 paragraph
- **Cohen's kappa** for binary fields (grace_typed, epistemic_rupture)
- **Krippendorff's alpha** for ordinal/nominal fields (grace_outcome, trigger_type)

### 7.4 Adjudication
1. Meet to review all disagreements
2. Discuss the textual evidence
3. Reach consensus or mark as "disputed"
4. If rules were unclear, revise guidelines and re-annotate affected stories

## 8. Copyright and Ethics

### 8.1 Fair Use
- Annotations reference paragraph indices, not full text
- Brief quotations for analysis fall under fair use
- Do not redistribute full story texts

### 8.2 Data Sharing
Share:
- Paragraph indices and annotation labels
- Character-offset boundaries (for alignment)
- Derived features (not raw text)

Do not share:
- Full story texts
- Extended quotations (> 300 words)

## 9. Example Annotation

```csv
story_id,story_title,edition,paragraph_start,paragraph_end,span_type,grace_typed,grace_outcome,trigger_type,epistemic_rupture,notes
goodman,"A Good Man Is Hard to Find","Complete Stories (FSG, 1971)",137,139,primary,1,accepted,violence,1,"The grandmother's gesture of recognition toward The Misfit; her head clears momentarily and she reaches out to him as 'one of my own children.'"
```

## 10. References

- O'Connor, Flannery. 1969. "On Her Own Work." In *Mystery and Manners: Occasional Prose*, edited by Sally Fitzgerald and Robert Fitzgerald, 107-118. New York: Farrar, Straus and Giroux.
- Ouyang, Jessica, and Kathleen McKeown. 2015. "Modeling Reportable Events as Turning Points in Narrative." In *Proceedings of EMNLP 2015*, 2253-2263.
- Otake, Takaki, Sho Yokoi, Naoya Inoue, Ryo Takahashi, Tatsuki Kuribayashi, and Kentaro Inui. 2020. "Modeling Event Salience in Narratives via Barthes' Cardinal Functions." In *Proceedings of COLING 2020*, 1784-1794.
