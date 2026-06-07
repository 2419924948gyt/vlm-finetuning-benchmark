# VLM Before-After Comparison

- Base predictions: data/predictions_base_sample.jsonl
- Adapted predictions: data/predictions_lora_sample.jsonl
- Samples: 2

## Aggregate Metrics

| Metric | Base | Adapted | Delta |
| --- | ---: | ---: | ---: |
| exact_match | 0.0000 | 1.0000 | +1.0000 |
| token_overlap | 0.2222 | 1.0000 | +0.7778 |
| char_f1 | 0.5964 | 1.0000 | +0.4036 |
| bleu1 | 0.2206 | 1.0000 | +0.7794 |
| bleu4 | 0.0000 | 1.0000 | +1.0000 |
| rouge_l | 0.2353 | 1.0000 | +0.7647 |

## Improved Cases
- Q: What changed in the highlighted region?
  - base: There is a visible object in the image.
  - adapted: A new building-like structure appears in the post-event image.
  - reference: A new building-like structure appears in the post-event image.
  - char_f1_delta: +0.2871
- Q: Is there a visible water-body expansion?
  - base: The water area may have changed.
  - adapted: No obvious water-body expansion is visible.
  - reference: No obvious water-body expansion is visible.
  - char_f1_delta: +0.5200
