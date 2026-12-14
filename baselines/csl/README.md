# Compositional Structure Learner on the same labels

`run_matched.py` runs the authors' SCAN grammar search with 16 partitions, up to five greedy steps per partition, empty seed rules and the released objective coefficients. The original source, configs and license are pinned in `UPSTREAM.json`. The adapter uses the original unification, objective, rule updates and parser with standard-library logging and local text-file I/O. [Qiu et al.](https://aclanthology.org/2022.naacl-main.323/) · [Released code](https://github.com/google-research/language/tree/81f9869d0b94dc8496e5b4f303e870fed395bf5e/language/compgen/csl)

The saved runs use the same labelled training TSVs as the corresponding NQG cases. The results count test targets derivable under the frozen CSL grammar using the authors' SCAN parser settings. Each grammar preserves its linked target spans. Thus the count is an upper bound on exact match for a latent derivation scorer restricted to that grammar. It measures the stand-alone grammar's capacity. The augmentation pipeline and its downstream T5 are a separate experimental condition.

Run the cases from the project directory after preparing the matched NQG sets. Add `--verify` to replay the stored grammars and score files.

```bash
PYTHONHASHSEED=0 python3 baselines/csl/run_matched.py --seeds 40 41 42 43 44 --labels 64 128
PYTHONHASHSEED=0 python3 baselines/csl/run_matched.py --seeds 40 41 42 43 44 --labels 128 --policy coverage
PYTHONHASHSEED=0 python3 baselines/csl/run_matched.py --seeds 40 41 42 43 44 --labels 128 --policy length_matched
```
