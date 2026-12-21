# Stamp

Contract-compiled, gate-verified, anytime deliverables for
Physical-Engineering's Last Exam (Kaggle, $400k, deadline 2027-01-05 23:59 UTC).

Chosen unanimously (4/4) by Arena, Qwen, DeepSeek and Design Arena in a
cross-fed idea tournament (no GLM). Spec: `../WINNER-Stamp-spec.md`.

Loop: deterministic intake + excerpt budgeter -> source-bounded
`contract.json` -> content-bearing anytime floor -> gated model solve
(tool loop, Python for arithmetic/binary formats) -> deterministic gates
(path/schema/placeholder/required/equation-residual) -> localized repair
(max 2) -> ring-fenced finalize. Ledger: 1 contract / 2 solve / 2 repair /
1 finalize reasoning calls; retries count.

Model: `google-cloud/gemini-3.8-flash` via evaluator-injected
`MODEL_BASE_URL` / `MODEL_API_KEY`. No keys in repo.

Status: D5 baseline code + unit/mock tests. Kit check and dev-set
artifacts pending official kit execution approval and local model access
(HF gated dataset token + GCP proxy or personal model key).
