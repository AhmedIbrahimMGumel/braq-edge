"""Recompute headline numbers of the manuscript from the shipped evidence CSVs and compare with the values printed in the paper.
Runs without a GPU:  python scripts/verify_claims.py"""
import sys
from pathlib import Path
import pandas as pd

D = Path(__file__).resolve().parents[1] / 'evidence' / 'data'
sel = pd.read_csv(D / 'competitive_test_comparison.csv'); uni = pd.read_csv(D / 'uniform_official_test_results.csv').set_index('model_id')
fp = pd.read_csv(D / 'baseline_fp32_test_results.csv').set_index('architecture'); st = pd.read_csv(D / 'method_budget_statistics.csv')
checks = []
def chk(name, got, want, tol=0.006): checks.append((name, got, want, abs(got - want) <= tol))
g = lambda m, b, c: float(sel[(sel.method == m) & (sel.budget_KiB == b)][c].iloc[0])
chk('FP32 ShuffleNetV2 top-1', float(fp.loc['shufflenet_v2_x0_5', 'test_top1']), 65.95)
chk('uniform W4A8 top-1', float(uni.loc['uniform_W4A8', 'test_top1']), 65.52); chk('uniform W4A8 storage KiB', float(uni.loc['uniform_W4A8', 'enhanced_storage_KiB']), 291.9, 0.06)
chk('uniform W2A8 top-1', float(uni.loc['uniform_W2A8', 'test_top1']), 35.84)
for b, want in [(192, 60.48), (224, 63.46), (256, 64.53), (288, 65.58), (320, 65.91)]: chk(f'A_ptq_additive @{b} KiB top-1', g('A_ptq_additive', b, 'test_top1'), want)
chk('D_dense_qat @192 top-1', g('D_dense_qat', 192, 'test_top1'), 47.10)
chk('A @256 storage KiB', g('A_ptq_additive', 256, 'enhanced_storage_KiB'), 255.7, 0.06)
r = st[(st.comparison == 'comparison_vs_uniform_W4') & (st.budget_KiB == 256) & (st.method_a == 'A_ptq_additive')].iloc[0]
chk('A - W4A8 @256 (points)', float(r.accuracy_difference_pp), -0.99); chk('A - W4A8 @256 Holm p', float(r.holm_adjusted_p), 0.042, 0.002)
ok = all(c[3] for c in checks)
for n, got, want, good in checks: print(f"{'PASS' if good else 'FAIL'}  {n:34s} got {got:.4f}  paper {want}")
print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED'); sys.exit(0 if ok else 1)
