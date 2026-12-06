# Task: tls-cert-chain-verify

**Category:** `security`  
**Difficulty:** `hard`

## Objective
Diagnose an expired intermediate CA in /app/certs and assemble a verified fullchain PEM at /app/certs/fullchain.pem.

## Verification Requirements
- Output artifact path: `/app/certs/verify.json`
- Required verified field/marker: `chain_valid`
- Execute cleanly inside an isolated offline (`no-network`) container.
