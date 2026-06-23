# Stage 7A August Policy Selection Report

Generated at UTC: `2026-06-21T03:49:40.688669+00:00`
Status: `PASS`

Stage 7A selects policies using calibration labels only. Test years are not read.

## Selected Policies

- `R1`: `threshold`, threshold=`0.5`, top_k_per_target_month=`nan`, precision=`0.024691358024691357`, recall=`0.027972027972027972`, f1=`0.02622950819672131`
- `R2`: `top_k_per_target_month`, threshold=`nan`, top_k_per_target_month=`500.0`, precision=`0.053`, recall=`0.09724770642201835`, f1=`0.0686084142394822`
- `R3`: `top_k_per_target_month`, threshold=`nan`, top_k_per_target_month=`20000.0`, precision=`0.078075`, recall=`0.399667263885334`, f1=`0.1306311958840507`
- `R4`: `threshold_or_top_k_per_target_month`, threshold=`0.5`, top_k_per_target_month=`250.0`, precision=`0.0055762081784386614`, recall=`0.14285714285714285`, f1=`0.01073345259391771`
- `R5`: `top_k_per_target_month`, threshold=`nan`, top_k_per_target_month=`5000.0`, precision=`0.0197`, recall=`0.17100694444444445`, f1=`0.035329985652797706`
- `R6`: `no_alert`, threshold=`nan`, top_k_per_target_month=`0.0`, precision=`0.0`, recall=`0.0`, f1=`0.0`
- `R7`: `threshold`, threshold=`0.7`, top_k_per_target_month=`nan`, precision=`0.13056594666344878`, recall=`0.4553872053872054`, f1=`0.20294476226202757`

## Overall Calibration Metrics

- Alerts: `61063`
- TP: `4468`
- Precision: `0.07317033227977662`
- Recall: `0.36946994128834865`
- F1: `0.12214992618513859`

## Warnings

- aug/R6 has only 0 calibration positives; using select_no_alert_and_flag_manual_review.
