# Verification

Final-network checks (November 2026):
- `scripts/run_submission_checks.py` ran **214 tests: 208 passed and 6 skipped**, with no failures. The skipped checks need local data, a stored development subset, or a recorded checkpoint.
- The new tests cover the final network (shapes, batch independence, masked inputs, prior-bias start, gradients, memorizing one batch), the final context (standardization, imputation, flags, history dropout), the three protocols, and pause and resume.
- `train_bshi.ipynb` ran end to end with `SMOKE = True`: two short epochs on the sweep subset raised validation AUROC from 0.73 to 0.78, the test-evaluation cell refused to run, and the model bundle was saved.
- An interrupted run resumes with the same losses and learning rates as an uninterrupted one; on real data the cosine schedule continued across a resume.
- The evaluation path, the single-use test guard, and bundle scoring were exercised with validation windows standing in for test windows.
- `scripts/validate_submission.py` checks the report (16 embedded figures, unique labels, resolved references), clean notebooks, aggregate-only result tables, and the 15-input specification. The report compiles locally in about 9 s.

Full training runs are produced with `train_bshi.ipynb`; the data pipeline is not rerun by these checks.

Run `scripts/run_submission_checks.py` for the focused tests and `scripts/validate_submission.py` for repository-structure checks.
