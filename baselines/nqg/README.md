# Matched SCAN MCD control with NQG

This runner uses the Apache-2.0 implementation from `google-research/language` at commit `81f9869d0b94dc8496e5b4f303e870fed395bf5e`. The vendored sources retain their original paths and contents. `UPSTREAM.json` records their SHA-256 digests and `LICENSE` is the license from the same commit. [Shaw et al., ACL 2021](https://aclanthology.org/2021.acl-long.75/) · [Upstream source and SCAN flags](https://github.com/google-research/language/blob/81f9869d0b94dc8496e5b4f303e870fed395bf5e/language/compgen/nqg/README.md)

From the `scan_induction` directory, run the three seed-42 cases with Python 3.9 or later and the standard library.

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 baselines/nqg/run_matched.py --seeds 42 --labels 128
```

The saved matrix uses seeds 40--44 for coverage at 128 and 418 pairs, length-matched and uniform at 128 pairs, and uniform at 64 pairs. The 418-pair uniform check uses seed 42. Add `--budget-file results/label_budget_uniform64.json` when replaying the 64-pair runs. The main README gives the commands for all 78 cases. A detached copy of `baselines/nqg` takes `--project /path/to/scan_induction`. `--output /path/to/results` keeps a replay separate from `results/nqg_matched`.

For longer uniform runs, `--memoize` caches calls to the original pure split-enumeration, span-count and rule-application helpers. The wrappers preserve each upstream result and reset the caches for each training run. The selected mode is recorded in each run's metrics and log.

The runner takes the ordered indices directly from `results/label_budget_test.json` for the specified policy, verifies train and test SHA-256 digests against `data/mcd/sources.json`, and fits both methods on the exact same selected pairs. Each run resets Python's random generator to its recorded seed. It calls upstream `induction_utils.induce_rules` directly, using SCAN's `sample_size=500`, `terminal_codelength=32` and `allow_repeated_target_nts=True`, plus the remaining official CLI defaults. `seed_exact_match=True` permits identity rules derived from the selected train pairs. The local adapter handles data loading, logging, rule text I/O and evaluation with the standard library. The selected TSV and induced grammar are written before opening the test.

Each completed case includes `selected_train.tsv`, `induction.log`, `rules.txt`, `metrics.json` and `evaluation.jsonl`. The runner reads the written grammar back with the upstream rule reader before evaluation. It records source coverage, exact match from a deterministic gold-blind decoder, and grammar oracle coverage. The deterministic decoder selects a derivation with the fewest rule applications and breaks ties by rule tree. It runs in the upstream QCFG chart parser.

The grammar bound calls upstream `qcfg_parser.can_parse` with the gold output at evaluation time. Each exported grammar preserves linked target slots, which makes substring pruning complete for exact reference membership. The resulting count bounds any ranker restricted to those derivations. The second bound adds the number of unparsed inputs, where the authors' hybrid can use its fallback. It allows a perfect prediction on each of those inputs.

`run_hybrid.py` fits a compact Transformer on the same labels, ranks the QCFG outputs and provides greedy decoding on inputs with no parse. The original paper used BERT for scoring and T5 as its fallback. The local hybrid uses one newly fitted Transformer for both and saves its own scores and weights in `results/nqg_hybrid`.
