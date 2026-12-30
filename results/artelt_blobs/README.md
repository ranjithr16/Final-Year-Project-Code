# Redoing Artelt's blobs

Run 2026-12-29. Paper: Artelt et al., arXiv 2104.02459, section 7.2.1 and Figure 2 (left).

## The setup

Two groups of points that feature 1 alone can separate. Then a third group arrives, so feature 2 starts to matter. Compare explanations for the same 200 points before and after the model is updated.

## 1. Their tool, their data: it reproduces

Same seed, data, model (naive Bayes) and counterfactual tool (`ceml`). One change: the free SCS solver, because theirs (MOSEK) needs a licence.

| Old minus new counterfactual | Lower quarter | Middle | Upper quarter |
|---|---|---|---|
| Feature 1 | -1.33 | -1.16 | -0.57 |
| Feature 2 | -4.10 | **-3.92** | -3.21 |

These line up with the boxes in their chart (compared by eye, the paper gives no table). 199 of 200 points used, the other was misclassified, which their script skips too.

## 2. Our three methods on the same kind of data

XGBoost instead of naive Bayes, 30 repeats, our usual scoring.

| Change in role | Feature 1 | Feature 2 | Feature 2 changed most |
|---|---|---|---|
| DiCE | 0.003 | 0.486 | 100% |
| NICE | 0.005 | 0.993 | 100% |
| SHAP | 0.817 | 0.615 | 0% |

With an extra group that changes nothing: DiCE 0.001 and 0.041, NICE 0 and 0, SHAP 0.318 and 0.007.

- **DiCE and NICE agree with Artelt:** feature 2 is what's new.
- **SHAP sees feature 2 arrive too, but feature 1 moves more.** Before, feature 1 got all the credit. After, the two share it about equally, so one drops while the other rises.
- **That isn't simply SHAP being wrong.** Feature 1 alone can no longer flip these points, so its role did change. Artelt's own chart has feature 1 moving as well.
- Some of SHAP's feature 1 change is only the mix of classes shifting, since it moves by 0.318 even when nothing really changed.

## Limits

- Only two features, so this is a check that old vs new comparison works, not a contest.
- The change is a new group of points, not a changed rule like our main tests.

## Rerun

Theirs needs its own environment (Python 3.11), because `ceml` clashes with our packages:

```bash
python3.11 -m venv .venv-artelt
.venv-artelt/bin/pip install "numpy==1.26.4" "scipy==1.12.0" "scikit-learn==1.4.2" "cvxpy==1.6.7" "jax==0.4.20" "jaxlib==0.4.20" "scs==3.4.0" pandas
.venv-artelt/bin/pip install --no-deps -r requirements-artelt.txt
.venv-artelt/bin/python experiments/artelt_reproduce.py
```

Ours: `.venv/bin/python experiments/artelt_blobs.py` (a few minutes).
