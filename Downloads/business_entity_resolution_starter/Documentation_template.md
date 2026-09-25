# Methodology

## Methodology used
A supervised pair-classification approach was used. Source 1 is treated as the reference source and each Source 1 record is compared with candidates from Source 2 and Source 3.

## Candidate generation / blocking
Candidates are produced by selective exact normalized-name blocks, selective exact normalized-address blocks, shared long numeric tokens, character TF-IDF nearest-neighbor retrieval on names, and character TF-IDF nearest-neighbor retrieval on addresses. The union of these blocking passes is the candidate set written to `candidate_pairs.tsv` and passed to the final matcher.

## Feature engineering
Pair features include normalized-string similarities (Levenshtein-style/fuzz ratios), token-set similarity, token Jaccard overlap, character TF-IDF retrieval signals via the candidate generator, exact normalized field indicators, country equality, numeric-token overlap, and length-ratio signals.

## Model architecture
The starter uses a scikit-learn logistic regression classifier with standardized pairwise features. Positive examples come from the supplied ground truth. Hard negatives are sampled from the most similar blocked non-matching pairs.

## Validation and decision rule
A holdout split is made by Source 1 entity so no entity appears in both training and validation. The decision threshold is tuned directly against the challenge's macro F0.5 metric, with separate thresholds for Source 2 and Source 3.

## Compliance
The pipeline uses only the supplied challenge files and standard open-source Python packages. It performs no external business-identity lookup, geocoding, API enrichment, or internet-based data augmentation.
