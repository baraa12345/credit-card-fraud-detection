"""Draft r4.1: wording-only corrections applied to the r4 main.tex (no numbers, tables, or references change)."""
import sys
p = sys.argv[1] if len(sys.argv) > 1 else "main.tex"
s = open(p).read()
E = [
 # 1. abstract: main evaluation vs RQ3
 (r"and a locked test set (56{,}746 transactions, 95 frauds) is evaluated once, with 50{,}000-resample stratified bootstrap intervals.",
  r"and the nine selected models receive a single main evaluation on a locked test set (56{,}746 transactions, 95 frauds), with 50{,}000-resample stratified bootstrap intervals."),
 # 2. abstract: RQ3 qualification
 (r"In a pre-specified demonstration, adding the 95 test frauds to SMOTE's seed pool, with everything else fixed, raised the measured PR-AUC of RF and XGBoost by 0.16--0.17 on the same test rows, but left LR unchanged; this contaminated procedure is not a valid performance estimate.",
  r"In a separate, pre-specified demonstration on the same locked test rows, the 95 test frauds were added to SMOTE's minority seed pool while the classifier settings, the number of synthetic samples, and the real training and test rows were held fixed. This also changed the synthetic distribution and neighbour structure. The contaminated procedure raised the measured PR-AUC of RF and XGBoost by 0.16--0.17 but left LR unchanged; it is not a valid performance estimate."),
 # 3. research gap
 (r"a single locked test evaluation, and paired confidence intervals;",
  r"a single main evaluation of all configurations on a locked test set, and paired confidence intervals;"),
 # 4. execution subsection
 (r"frozen before the test set was opened once for the main evaluation and once for RQ3.",
  r"frozen before the locked test rows were opened. The access controller allowed them to be read twice: once for the single main evaluation of the nine valid models, and once afterwards for the separate, pre-specified RQ3 contamination demonstration, which uses the same rows."),
 # 5. discussion RQ3 qualification
 (r"Letting the 95 test frauds into SMOTE's seed pool, with everything else fixed, inflated the measured PR-AUC of both tree ensembles to 0.97--0.99.",
  r"Letting the 95 test frauds into SMOTE's minority seed pool inflated the measured PR-AUC of both tree ensembles to 0.97--0.99. The classifier settings, the number of synthetic samples, and the real training and test rows were held fixed, but the seed pool and therefore the synthetic distribution and neighbour structure changed."),
 # 6. conclusion
 (r"Under a leakage-free protocol with training-only selection and a single locked test evaluation,",
  r"Under a leakage-free protocol with training-only selection and a single main evaluation of the nine valid models on a locked test set,"),
 (r"A matched contamination demonstration showed that adding test frauds to SMOTE's seed pool can inflate",
  r"A separate, matched contamination demonstration on the same test rows showed that adding test frauds to SMOTE's minority seed pool can inflate"),
]
for old, new in E:
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)
s = s.replace("IEEE Conference paper, Draft r4 (5 Dec 2026)", "IEEE Conference paper, Draft r4.1 (5 Dec 2026; wording corrections to r4)")
open(p, "w").write(s); print(len(E), "edits applied")
