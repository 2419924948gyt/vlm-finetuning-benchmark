# VLM Evaluation Report

- Samples: 2
- Exact match: 0.0000
- Token overlap: 0.6945
- Character F1: 0.8574
- BLEU-1: 0.6868
- BLEU-4: 0.3377
- ROUGE-L: 0.7433

## Category Breakdown
- remote_sensing_change: exact=0.0000, char_f1=0.8574, bleu1=0.6868, rouge_l=0.7433, n=2

## Error Cases
- Q: What changed in the highlighted region?
  - prediction: A new structure appears in the post-event image.
  - reference: A new building-like structure appears in the post-event image.
- Q: Is there a visible water-body expansion?
  - prediction: No visible expansion is observed.
  - reference: No obvious water-body expansion is visible.
