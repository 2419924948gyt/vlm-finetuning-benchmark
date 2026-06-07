# VLM Evaluation Report

- Samples: 2
- Exact match: 0.0000
- Token overlap: 0.4166
- Character F1: 0.3428
- BLEU-1: 0.0721
- BLEU-4: 0.0000
- ROUGE-L: 0.0818

## Category Breakdown
- remote_sensing_change: exact=0.0000, char_f1=0.3428, bleu1=0.0721, rouge_l=0.0818, n=2

## Error Cases
- Q: What changed in the highlighted region?
  - prediction: The highlighted region shows an increase in the area of the green square and the red rectangle. The green square has expanded to fill more of the highlighted region, while the red rectangle has also increased in size, encompassing a larger portion of the green square.
  - reference: A new building-like structure appears in the post-event image.
- Q: Is there a visible water-body expansion?
  - prediction: Yes, there is a visible water-body expansion in the image on the right side. The green area represents the water body, and it appears to be larger or more expansive compared to the left side of the image.
  - reference: No obvious water-body expansion is visible.
