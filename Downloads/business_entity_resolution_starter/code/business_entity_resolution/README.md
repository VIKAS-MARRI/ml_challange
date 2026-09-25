# Business Entity Resolution starter

This is a classical supervised entity-resolution pipeline designed around the challenge's precision-heavy macro F0.5 metric.

## Approach

1. Normalize names, addresses, countries, punctuation, accents and legal suffixes.
2. Generate candidates independently against Source 2 and Source 3 using:
   - selective exact normalized-name blocks
   - selective exact normalized-address blocks
   - shared long numeric-address tokens (PIN/ZIP/building/phone-like strings)
   - character TF-IDF nearest neighbors on names
   - character TF-IDF nearest neighbors on addresses
3. Build pairwise features from name, address, country and numeric overlap.
4. Train logistic regression on positive ground-truth pairs plus hard negatives from the blocked candidates.
5. Hold out Source-1 entities for validation and grid-search separate S2/S3 probability thresholds for macro F0.5.
6. Refit on all training entities and infer test matches.
7. Write `matching_results.tsv` and `candidate_pairs.tsv`.

No external business lookup, geocoding, APIs or external entity database is used.

## Run

From the challenge `student_resource/` directory:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
pip install -r code/business_entity_resolution/requirements.txt
python code/business_entity_resolution/src/pipeline.py --data-dir dataset --output-dir output
python utils/validate_submission.py --matching output/matching_results.tsv --candidate output/candidate_pairs.tsv --test-dir dataset/test
```

## Next optimization steps

The blocker recall is the first number to inspect. If validation blocker recall is below ~0.98, increase name/address top-k or add another blocking rule before trying a more complicated model. Then inspect false positives at the chosen thresholds and add features/rules for the recurring error patterns.
