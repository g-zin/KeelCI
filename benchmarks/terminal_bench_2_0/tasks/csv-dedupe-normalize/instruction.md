# Task: csv-dedupe-normalize

**Category:** `data-processing`  
**Difficulty:** `easy`

## Objective
Deduplicate UTF-8 customer CSV rows by normalized email and write sorted records to /app/clean_customers.csv.

## Verification Requirements
- Output artifact path: `/app/clean_customers.csv`
- Required verified field/marker: `normalized_email`
- Execute cleanly inside an isolated offline (`no-network`) container.
