import json, re, shutil
import pandas as pd
O = "/home/claude/credit_card_fraud_detection/experiment_outputs/"
P = "/home/claude/overleaf/CS4082_Fraud_Detection_IEEE/"
sel = json.load(open(O + "selected_configs.json")); tm = json.load(open(O + "test_metrics.json"))
ci = json.load(open(O + "bootstrap_ci.json")); pc = pd.read_csv(O + "paired_comparisons.csv")
thr = json.load(open(O + "thresholds.json"))["thresholds"]
rq3 = pd.read_csv(O + "reports/rq3/rq3_results.csv"); rb = json.load(open(O + "reports/rq3/rq3_bootstrap_ci.json"))["seed_mean"]
M = tm["metrics"]; I = ci["intervals"]
CL = {"LR": "LR", "RF": "RF", "XGB": "XGB"}; ST = {"none": "None", "class_weight": "CW", "smote": "SMOTE"}

def settings(c):
    s = sel["selected"][c]; p = s["params"]
    if "C" in p: t = f"$C={p['C']:g}$"
    elif "min_samples_leaf" in p:
        t = ("depth 12" if p["max_depth"] == 12 else "full depth") + f", leaf {p['min_samples_leaf']}"
    else: t = f"depth {p['max_depth']}, lr {p['learning_rate']:g}"
    if s["smote_ratio"] is not None: t += f", $r={s['smote_ratio']:g}$"
    return t

cv_rows = []
for c in sorted(sel["selected"]):
    s = sel["selected"][c]; b = r"\textbf{%s}" if c == "C8" else "%s"
    cv_rows.append(" & ".join([b % c, CL[s["classifier"]] + " / " + ST[s["strategy"]], settings(c),
                    b % f"{s['cv_mean_ap']:.4f} $\\pm$ {s['cv_sd_ap']:.4f}", f"{thr[c]['threshold']:.4f}" if c != "C2" else "0.999999"]) + r" \\")
test_rows = []
for c in sorted(M):
    m = M[c]; t = m["at_t_star"]; b = r"\textbf{%s}" if c == "C8" else "%s"
    test_rows.append(" & ".join([b % c, CL[m["classifier"]], ST[m["strategy"]],
        b % f"{m['average_precision']:.3f} [{I[c]['average_precision']['ci95'][0]:.3f}, {I[c]['average_precision']['ci95'][1]:.3f}]",
        f"{m['roc_auc']:.3f} [{I[c]['roc_auc']['ci95'][0]:.3f}, {I[c]['roc_auc']['ci95'][1]:.3f}]",
        f"{t['precision']:.3f}", f"{t['recall']:.3f}",
        f"{t['f1']:.3f} [{I[c]['f1@t_star']['ci95'][0]:.3f}, {I[c]['f1@t_star']['ci95'][1]:.3f}]",
        f"{t['mcc']:.3f}", f"{t['tp']}/{t['fp']}/{t['fn']}"]) + r" \\")
lab = {"none": "none", "class_weight": "class wt.", "smote": "SMOTE"}
pc_rows = []
for i, r in pc.iterrows():
    if i == 0: pc_rows.append(r"\multicolumn{5}{@{}l}{\textit{RQ1: classifiers within each strategy}} \\")
    if i == 9: pc_rows.append(r"\midrule" + "\n" + r"\multicolumn{5}{@{}l}{\textit{RQ2: strategies within each classifier}} \\")
    a, w = r.label.split(" | ")
    a = a.replace("class_weight", "CW").replace("smote", "SMOTE").replace("none", "none").replace(" - ", "$-$")
    w = w.split("=")[1]; w = {"class_weight": "CW", "smote": "SMOTE", "none": "none"}.get(w, w)
    pc_rows.append(f"{a} ({w}) & ${r.diff_B_minus_A:+.3f}$ & $[{r.ci95_low:+.3f}, {r.ci95_high:+.3f}]$ & "
                   f"$[{r.ciadj_low:+.3f}, {r.ciadj_high:+.3f}]$ & {'\\textbf{yes}' if r.distinguishable_bonferroni else 'no'}" + r" \\")
rq3_rows = []
for c in ["C3", "C6", "C9"]:
    d = rq3[rq3.config == c]; s = rb[c]; ex = int(((d.delta_ap_ci95_low > 0) | (d.delta_ap_ci95_high < 0)).sum())
    rq3_rows.append(f"{c} & {d.ap_A.mean():.3f} & {d.ap_L.mean():.3f}$^\\dagger$ & ${s['mean_delta_ap']:+.3f}$ & "
                    f"$[{s['min_delta_ap']:+.3f}, {s['max_delta_ap']:+.3f}]$ & {ex}/5 & ${d.delta_recall.mean():+.3f}$ \\\\")
V = dict(CV="\n".join(cv_rows), TEST="\n".join(test_rows), PC="\n".join(pc_rows), RQ3="\n".join(rq3_rows),
         adj=f"{pc.adj_level.iloc[0]*100:.2f}")

s = open(P + "main.tex").read()
# ---------------- header / title / abstract ----------------
s = re.sub(r"% =+\n%  CS4082 Machine Learning.*?% =+\n\\documentclass", lambda _: r"""% =====================================================================
%  CS4082 Machine Learning -- Research Project (Dr. Malak Abdullah)
%  IEEE Conference paper, Draft r4 (5 Dec 2026): all results from the executed,
%  logged experiments (experiment package v0.5.0). Sources of every number:
%  selected_configs.json, thresholds.json, test_metrics.json, bootstrap_ci.json
%  (50,000 resamples), paired_comparisons.csv, reports/rq3/rq3_results.csv.
% =====================================================================
\documentclass""", s, flags=re.S)
s = s.replace(r"""\newcommand{\pending}[1]{\textcolor{red}{\textbf{[PENDING: #1]}}}
\newcommand{\TBD}{\textcolor{red}{\textbf{--}}}
\newcommand{\figplaceholder}[2]{%
  \fbox{\parbox[c][#2][c]{0.92\columnwidth}{\centering\small
  \textcolor{red}{\textbf{Figure placeholder -- pending experiments}}\\[2pt]#1}}}
""", "")
s = s.replace("% ---- Draft markers (remove once real results are inserted) ----------\n", "")
s = s.replace(r"""XGBoost\\
{\large\textcolor{red}{DRAFT -- Academic Phase 2. Experiments not yet executed; no results are reported.}}}""", "XGBoost}")
a = s.index(r"\begin{abstract}"); b = s.index(r"\end{abstract}")
s = s[:a] + r"""\begin{abstract}
Credit card fraud detection is a highly imbalanced classification problem: in the public ULB dataset only 0.17\% of transactions are fraudulent. We compare Logistic Regression (LR), Random Forest (RF), and XGBoost under three imbalance strategies (no resampling, class weighting, and SMOTE) in a leakage-free protocol. Scaling and SMOTE are refitted inside every training fold; hyperparameters, the primary model, and decision thresholds are chosen by five-fold cross-validation on training data only; and a locked test set (56{,}746 transactions, 95 frauds) is evaluated once, with 50{,}000-resample stratified bootstrap intervals. The primary model chosen by cross-validation, class-weighted XGBoost, reached a test PR-AUC (average precision) of 0.827 (95\% CI 0.750--0.897) and detected 72 of the 95 test frauds with 3 false alarms. Both tree ensembles outperformed LR under every strategy (6 of 6 Bonferroni-adjusted comparisons), whereas none of the nine strategy comparisons (class weighting or SMOTE versus none, and SMOTE versus class weighting) was statistically distinguishable. In a pre-specified demonstration, adding the 95 test frauds to SMOTE's seed pool, with everything else fixed, raised the measured PR-AUC of RF and XGBoost by 0.16--0.17 on the same test rows, but left LR unchanged; this contaminated procedure is not a valid performance estimate. On this dataset, the choice of classifier mattered more than the imbalance strategy, and one leaky oversampling step changed the headline metric more than any valid modelling choice.
""" + s[b:]
# ---------------- introduction roadmap ----------------
s = s.replace(r"""Section~\ref{sec:related} reviews related work and Section~\ref{sec:gap} states the research gap. Sections~\ref{sec:data}--\ref{sec:design} describe the data, methodology, and evaluation protocol. Section~\ref{sec:results} contains placeholders for results, followed by limitations and provisional conclusions.""",
r"""In brief, both tree ensembles had a clearly higher PR-AUC than LR, supporting H1. No imbalance strategy changed PR-AUC distinguishably for any classifier, so H2 is not supported at the pre-specified significance level. The contaminated SMOTE procedure inflated the tree ensembles' measured PR-AUC far beyond any valid difference.

Section~\ref{sec:related} reviews related work and Section~\ref{sec:gap} states the research gap. Sections~\ref{sec:data}--\ref{sec:design} describe the data, methodology, and evaluation protocol. Section~\ref{sec:results} reports and discusses the results, followed by limitations and conclusions.""")
s = s.replace(r"\section{Dataset and Preprocessing (Completed)}", r"\section{Dataset and Preprocessing}")
s = s.replace(r"Table~\ref{tab:data} summarises the verification and preprocessing steps, which have been \textbf{executed and verified}.",
              r"Table~\ref{tab:data} summarises the verification and preprocessing steps.")
s = s.replace(r"\caption{Completed data verification and preprocessing}", r"\caption{Data verification and preprocessing}")
s = s.replace(r"LR & L2, lbfgs, max\_iter 5000 &", r"LR & L2 ($\ell_1$ ratio 0), lbfgs, max\_iter 5000 &")
s = s.replace("Working hypotheses, to be tested rather than assumed, are that", "Two hypotheses were fixed before any experiment: that")
s = s.replace("The intended contributions are:", "The contributions are:")
# ---------------- execution subsection (before Reproducibility) ----------------
s = s.replace(r"""\subsection{Reproducibility}
All random steps""", r"""\subsection{Execution}
All 300 cross-validation fits were run on a 2-vCPU cloud machine (Python 3.13, scikit-learn 1.9.1, imbalanced-learn 0.14.2, XGBoost 3.4.1). The runtime check projected 1.7~h, below the 8~h limit, so the pre-specified SMOTE fallback was not needed and all 60 candidates were evaluated. One environment restart interrupted the run after 166 fits. It resumed from verified checkpoints without refitting or duplicating any fold, and every result was re-validated (60 candidates $\times$ 5 folds, with hashes of the out-of-fold predictions) before selection. The nine selected pipelines were refitted on all training rows and frozen before the test set was opened once for the main evaluation and once for RQ3. The bootstrap was first run with 2{,}000 resamples and then, before the results were finalised, recomputed with 50{,}000 from the same seeded stream, because 2{,}000 left only about three resamples in each Bonferroni-adjusted tail. No conclusion changed. Models, predictions, and thresholds were not altered at any point.

\subsection{Reproducibility}
All random steps""")
s = s.replace(r" A synthetic-data check verified the class-weight wrapper, the exact synthetic counts, the separation of original and synthetic rows, the out-of-fold workflow, and the access controller.",
              r" An automated suite of 87 tests on synthetic data (74 of them in place before the first real-data run) checks the pipelines, the class-weight wrapper, the exact SMOTE counts, checkpoint recovery, grid validation, the bootstrap code, and the access controller.")
# ---------------- results, discussion, limitations, conclusion ----------------
a = s.index(r"\section{Results and Discussion}"); b = s.index(r"\bibliographystyle{IEEEtran}")
new = r"""\section{Results and Discussion}\label{sec:results}
\subsection{Cross-Validation and Model Selection}
Table~\ref{tab:cvres} lists the candidate selected for each configuration and its frozen threshold. The tree ensembles reached a mean CV AP of 0.835--0.858, against 0.740--0.756 for LR. Class-weighted XGBoost (C8) had the highest mean CV AP, 0.8578, and no other configuration was within the 0.001 tie margin. C8 was therefore fixed as the primary model before the test set was opened. In C3 and C6 a simpler candidate within 0.001 of the best was selected, as pre-specified. Fold-to-fold standard deviations (0.027--0.035) are of the same size as most differences between configurations, which is why CV results are treated descriptively only.

\begin{table}[t]
\caption{Selected candidates, cross-validated AP (5 folds, training data only), and frozen OOF thresholds}
\label{tab:cvres}
\centering
\scriptsize
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{@{}lllcc@{}}
\toprule
\textbf{ID} & \textbf{Model / strategy} & \textbf{Selected settings} & \textbf{CV AP} & $t^*$ \\
\midrule
%(CV)s
\bottomrule
\end{tabular}\\[2pt]
\parbox{0.95\columnwidth}{\scriptsize CW: class weighting. Bold: primary model, chosen by CV before test access. $t^*$ maximises out-of-fold F1; C2's value is 0.999999 because class weighting pushes LR probabilities towards 1.}
\end{table}

\subsection{Main Test Evaluation}
Table~\ref{tab:testres} and Fig.~\ref{fig:pr} report the single main evaluation on the locked test set. The primary model C8 reached AP 0.827 (95\%% CI 0.750--0.897) and ROC-AUC 0.974. At its frozen threshold it flagged 75 of the 56{,}746 transactions: 72 of the 95 frauds (recall 0.758) with 3 false alarms (precision 0.960). All tree-ensemble configurations scored AP 0.788--0.835, and all LR configurations 0.672--0.689.

The test ranking differed slightly from the CV ranking: C7 (XGBoost without resampling) had the highest test AP, 0.835. This difference from C8 is one of the pre-specified comparisons ($-0.009$ for C8 relative to C7) and is not distinguishable (Table~\ref{tab:paired}). As pre-registered, C8 remains the primary model and the test ranking is descriptive. Test AP was lower than mean CV AP for every configuration: by 0.016--0.050 for the ensembles and by about 0.07 for LR. With only 95 test frauds, the AP intervals are 0.14--0.21 wide.

\begin{table*}[t]
\caption{Main test evaluation (56{,}746 rows, 95 frauds); stratified bootstrap 95\%% CIs, 50{,}000 resamples; threshold metrics at the frozen OOF threshold $t^*$}
\label{tab:testres}
\centering
\footnotesize
\begin{tabular}{@{}lllcccccc c@{}}
\toprule
\textbf{ID} & \textbf{Classifier} & \textbf{Strategy} & \textbf{AP (PR-AUC) [95\%% CI]} & \textbf{ROC-AUC [95\%% CI]} & \textbf{Precision} & \textbf{Recall} & \textbf{F1 [95\%% CI]} & \textbf{MCC} & \textbf{TP/FP/FN} \\
\midrule
%(TEST)s
\bottomrule
\end{tabular}\\[2pt]
\parbox{0.95\textwidth}{\scriptsize CW: class weighting. Bold: primary model (selected by training-only CV). Precision, recall, and MCC intervals are in the supplementary \texttt{bootstrap\_ci.json}. At the reference threshold 0.5, F1 was lower than at $t^*$ for 7 of 9 configurations (exceptions: C4 and C8).}
\end{table*}

\begin{figure*}[t]
\centering
\includegraphics[width=0.92\textwidth]{figures/test_pr_curves.pdf}
\caption{Precision--recall curves on the test set, grouped by classifier; dots mark the frozen OOF thresholds $t^*$; the dashed line is the fraud prevalence (0.0017).}
\label{fig:pr}
\end{figure*}

\subsection{Pre-Specified Paired Comparisons (RQ1, RQ2)}
Table~\ref{tab:paired} lists the 18 pre-specified AP differences, computed on shared bootstrap resamples. A difference is called distinguishable only if its Bonferroni-adjusted (%(adj)s\%%) interval excludes zero.
\begin{itemize}
\item \textbf{RQ1.} Seven of the nine classifier comparisons are distinguishable. Random Forest and XGBoost each exceed LR under every strategy, by 0.099 to 0.155. XGBoost exceeds Random Forest only without resampling ($+0.048$, adjusted CI $[+0.008, +0.106]$). With class weighting or SMOTE, the two ensembles are not distinguishable.
\item \textbf{RQ2.} None of the nine strategy comparisons is distinguishable. The point estimates differ in direction between classifiers: they are positive for Random Forest ($+0.011$ to $+0.031$) and negative for XGBoost ($-0.016$ to $-0.008$). Every interval nevertheless contains zero, so no interaction is claimed. Only RF SMOTE versus none has an unadjusted 95\%% interval that excludes zero, $[+0.001, +0.066]$, which the pre-specified rule does not count.
\end{itemize}

\begin{table}[t]
\caption{The 18 pre-specified paired comparisons: $\Delta$AP $=$ AP(first) $-$ AP(second); 50{,}000 paired stratified bootstrap resamples}
\label{tab:paired}
\centering
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
\textbf{Comparison} & \textbf{$\Delta$AP} & \textbf{95\%% CI} & \textbf{Bonferroni CI} & \textbf{Dist.} \\
\midrule
%(PC)s
\bottomrule
\end{tabular}\\[2pt]
\parbox{0.95\columnwidth}{\scriptsize CW: class weighting. Bonferroni level $1-0.05/18$. ``Dist.'': adjusted interval excludes 0. Monte Carlo check: adjusted bounds computed on two halves of 25{,}000 resamples differ by at most 0.0044.}
\end{table}

\subsection{RQ3: Contamination Demonstration}
Table~\ref{tab:rq3} and Fig.~\ref{fig:rq3} summarise the five seeds per configuration. All count and row-separation assertions passed for the 15 arm pairs. At seed 42, Arm~A reproduced the main experiment's synthetic rows and test predictions exactly (maximum absolute difference $1.1\times10^{-16}$), so Arm~A is the valid main-experiment procedure. The direction and size of $\Delta$ depended on the classifier.
\begin{itemize}
\item \textbf{Tree ensembles.} For RF and XGBoost with SMOTE, the contaminated procedure raised test AP by a mean of $+0.162$ and $+0.175$, to 0.97--0.99. Every per-seed 95\%% interval excluded zero. The increase came almost entirely from recall at the frozen threshold: 90--93 of the 95 test frauds were detected instead of 69--72, with at most one extra false positive.
\item \textbf{Logistic Regression.} With SMOTE, $\Delta$ was negligible (mean $-0.001$); all five intervals contained zero.
\end{itemize}
The ensemble effects are 13--27 times the seed-to-seed spread of valid Arm~A AP, and larger than every valid difference in Table~\ref{tab:paired}. Arm~L values are a contaminated procedure, not a valid performance estimate. They appear only in this subsection and play no part in model selection or in the main results.

\begin{table}[t]
\caption{RQ3: test AP of the valid (A) and contaminated (L) SMOTE procedures, five seeds}
\label{tab:rq3}
\centering
\footnotesize
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
\textbf{ID} & \textbf{AP$_A$} & \textbf{AP$_L$} & \textbf{Mean $\Delta$} & \textbf{Range of $\Delta$} & \textbf{CI excl.\ 0} & \textbf{Mean $\Delta$Rec.} \\
\midrule
%(RQ3)s
\bottomrule
\end{tabular}\\[2pt]
\parbox{0.95\columnwidth}{\scriptsize AP values are means over seeds 42--46; $\Delta=\mathrm{AP}_L-\mathrm{AP}_A$; CIs from a paired stratified bootstrap (50{,}000 resamples); $\Delta$Rec.\ at Arm~A's $t^*$. $^\dagger$Contaminated procedure -- not a valid performance estimate.}
\end{table}

\begin{figure*}[t]
\centering
\includegraphics[width=0.92\textwidth]{figures/rq3_delta_ap.pdf}
\caption{RQ3: $\Delta$AP per SMOTE seed with paired 95\%% bootstrap intervals; the dashed line is the five-seed mean. Arm~L is a contaminated procedure, not a valid performance estimate.}
\label{fig:rq3}
\end{figure*}

\subsection{Discussion}
\textit{Classifier choice (RQ1, H1).} The leakage-free comparison supports H1. Both tree ensembles ranked fraud cases distinguishably better than LR, whichever imbalance strategy was used. XGBoost and Random Forest were close: their difference was distinguishable only without resampling. Rankings on this dataset differ between studies, with XGBoost ahead of RF in AUPRC in~\cite{leevy2023} but the two nearly equal in~\cite{andradearenas2025}. Our paired intervals suggest that, at this test-set size, such ensemble rankings are often within sampling uncertainty. Absolute values are not directly comparable across studies, because their protocols, splits, and duplicate handling differ.

\textit{Imbalance strategy (RQ2, H2).} Class weighting and SMOTE did not change PR-AUC distinguishably for any classifier, so H2 is not supported at the pre-specified level. The opposite-signed point estimates for RF and XGBoost are hypothesis-generating only. This is consistent with reports that imbalance corrections need not improve discrimination~\cite{vandengoorbergh2022}, and that their benefit depends on the learner and the data~\cite{dalpozzolo2015when}. The strategies did change the probability scale. Class-weighted LR concentrated scores near 1, giving $t^*=0.999999$ (1{,}476 alerts at threshold 0.5 against 84 at $t^*$). This shows why thresholds must be selected on training data, as threshold optimisation studies on this dataset also stress~\cite{leevy2023}.

\textit{Primary model in practice.} C8 flagged about 0.13\%% of test transactions and missed 23 of 95 frauds. Its precision of 0.96 matches settings where investigators can review only a limited number of alerts~\cite{dalpozzolo2018realistic}; recall, however, is the main remaining weakness. The interval widths show how much uncertainty 95 test frauds leave, even for the best configuration.

\textit{Contamination (RQ3).} Letting the 95 test frauds into SMOTE's seed pool, with everything else fixed, inflated the measured PR-AUC of both tree ensembles to 0.97--0.99. That apparent gain is larger than any valid comparison in this study, while the linear model was unaffected. This agrees with the near-perfect scores reported for SMOTE-before-split pipelines on the same data~\cite{hayat2025}, and with the general warnings about oversampling before evaluation~\cite{santos2018,kapoor2023}. It adds a matched, same-test-rows measurement of how large the inflation can be. A plausible reading is that synthetic points interpolated towards test frauds create small fraud regions around exactly the rows later scored. Flexible, locally adaptive learners can fit such regions, whereas a single linear boundary cannot. The design does not separate this from the accompanying change in the synthetic distribution and neighbour structure, so we do not claim it as the cause. The practical lesson is procedural: on this dataset, one oversampling step fitted on the wrong rows changed the headline metric more than any modelling choice we compared.

% =====================================================================
\section{Limitations}
\begin{itemize}
\item \textbf{One small, short dataset.} The study uses a single public dataset covering two days, so the split is random and stratified rather than time-based. Concept drift is not tested, and V1--V28 are anonymised.
\item \textbf{Few test frauds.} The test set has only 95 frauds, so the intervals are wide (AP width 0.14--0.21) and differences of a few hundredths cannot be resolved.
\item \textbf{Bootstrap scope.} The intervals capture test-set sampling only, not training variability: each configuration is one fitted model.
\item \textbf{Tuning budget.} The fixed grid favours fairness and feasibility over maximal tuning, and Random Forest uses 100 trees.
\item \textbf{Threshold transfer.} OOF thresholds were applied to models refitted on all training data. C2's threshold, close to 1, makes its AP sensitive to score differences of about $10^{-16}$ (about $10^{-5}$ in AP).
\item \textbf{RQ3 scope.} The RQ3 difference reflects a contaminated procedure, not a pure leakage effect: Arm~L also changes the synthetic-sample distribution and neighbour structure, and it reuses Arm~A's threshold. RQ3 uses five SMOTE seeds, one contamination type, one SMOTE ratio ($r=0.1$), and one fixed setting per classifier. The optional descriptive SMOTE-before-split example was not run.
\end{itemize}

% =====================================================================
\section{Conclusion and Future Work}
Under a leakage-free protocol with training-only selection and a single locked test evaluation, both tree ensembles detected credit card fraud distinguishably better than Logistic Regression on the ULB dataset. Neither class weighting nor SMOTE changed PR-AUC distinguishably for any classifier. The primary model, class-weighted XGBoost chosen by cross-validation, reached a test PR-AUC of 0.827 (95\%% CI 0.750--0.897) with 72 of 95 frauds detected at 3 false alarms. A matched contamination demonstration showed that adding test frauds to SMOTE's seed pool can inflate the measured PR-AUC of tree ensembles by about 0.16--0.17 on identical test rows, more than any valid difference observed. Results that oversample before the train/test split should therefore not be compared with leakage-free ones. Future work includes time-ordered evaluation and concept drift, larger or multiple fraud datasets, cost-based thresholds, calibration, and RQ3 variants that separate the effect of the synthetic distribution from test-case information.

"""
body = new.replace("%%", "%")
for k, v in V.items():
    body = body.replace("%(" + k + ")s", v)
assert "%(" not in body
s = s[:a] + body + s[b:]
assert r"\pending" not in s and "PENDING" not in s and "placeholder" not in s.lower()
open(P + "main.tex", "w").write(s)
shutil.copy(O + "figures_v2/test_pr_curves.pdf", P + "figures/test_pr_curves.pdf")
shutil.copy(O + "reports/rq3/figures/rq3_delta_ap.pdf", P + "figures/rq3_delta_ap.pdf")
print("ok")
