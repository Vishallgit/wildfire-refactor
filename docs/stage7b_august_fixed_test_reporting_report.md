# Stage 7B August Fixed Test Reporting Report

Generated at UTC: `2026-06-21T04:00:54.975161+00:00`
Status: `PASS`

Stage 7B applies the frozen Stage 7A policy to test years for reporting only.
No thresholds or top-K values are changed in this stage.

## Overall Test Metrics

- Alerts: `66948`
- TP: `7379`
- Precision: `0.110219872139571`
- Recall: `0.3588309667379887`
- F1: `0.16863972940853825`

## Region Metrics

- `R1`: policy=`threshold`, alerts=`386`, tp=`0`, precision=`0.0`, recall=`0.0`, f1=`0.0`
- `R2`: policy=`top_k_per_target_month`, alerts=`1000`, tp=`63`, precision=`0.063`, recall=`0.09`, f1=`0.07411764705882352`
- `R3`: policy=`top_k_per_target_month`, alerts=`40000`, tp=`4989`, precision=`0.124725`, recall=`0.3452834106166517`, f1=`0.18325405425260338`
- `R4`: policy=`threshold_or_top_k_per_target_month`, alerts=`500`, tp=`16`, precision=`0.032`, recall=`0.08205128205128205`, f1=`0.04604316546762589`
- `R5`: policy=`top_k_per_target_month`, alerts=`10000`, tp=`301`, precision=`0.0301`, recall=`0.258147512864494`, f1=`0.05391366648755149`
- `R6`: policy=`no_alert`, alerts=`0`, tp=`0`, precision=`0.0`, recall=`0.0`, f1=`0.0`
- `R7`: policy=`threshold`, alerts=`15062`, tp=`2010`, precision=`0.1334484132253353`, recall=`0.5407586763518967`, f1=`0.21406890675754836`
