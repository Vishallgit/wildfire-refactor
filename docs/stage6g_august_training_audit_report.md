# Stage 6G August Training Audit Report

Generated at UTC: `2026-06-21T03:27:43.459864+00:00`
Status: `PASS`

## Purpose

Stage 6G audits completed Stage 6F model training artifacts before
Stage 7 calibration-only policy selection. It is metadata-only: it
does not rebuild features, train models, load model weights, select
thresholds, or use test labels for selection.

## Summary

- Month: `aug`
- Regions checked: `7`
- Regions passed: `7`
- Regions with warnings: `1`
- Errors: `0`
- Warnings: `1`
- Stage 7 gate: `OPEN`

## Region Inventory

- `R1`: ok=`True`, checkpoint=`True`, metrics=`True`, no-test-audit=`True`, warnings=`0`
- `R2`: ok=`True`, checkpoint=`True`, metrics=`True`, no-test-audit=`True`, warnings=`0`
- `R3`: ok=`True`, checkpoint=`True`, metrics=`True`, no-test-audit=`True`, warnings=`0`
- `R4`: ok=`True`, checkpoint=`True`, metrics=`True`, no-test-audit=`True`, warnings=`0`
- `R5`: ok=`True`, checkpoint=`True`, metrics=`True`, no-test-audit=`True`, warnings=`0`
- `R6`: ok=`True`, checkpoint=`True`, metrics=`True`, no-test-audit=`True`, warnings=`1`
- `R7`: ok=`True`, checkpoint=`True`, metrics=`True`, no-test-audit=`True`, warnings=`0`

## Calibration Metrics

- `R1`: positives=`143`, AUPRC=`0.0017166397982204`, AUROC=`0.6571329107006437`, precision@0.5=`0.0246913580246913`, recall@0.5=`0.0279720279720279`, F1@0.5=`0.0262295081967213`
- `R2`: positives=`545`, AUPRC=`0.0179606308581875`, AUROC=`0.912474226969992`, precision@0.5=`0.037122969837587`, recall@0.5=`0.146788990825688`, F1@0.5=`0.0592592592592592`
- `R3`: positives=`7814`, AUPRC=`0.0636711431178788`, AUROC=`0.9135156633638788`, precision@0.5=`0.0384449476976167`, recall@0.5=`0.7299718454056822`, F1@0.5=`0.0730429883085118`
- `R4`: positives=`63`, AUPRC=`0.0031814508809037`, AUROC=`0.8800148885823592`, precision@0.5=`0.0052562417871222`, recall@0.5=`0.1269841269841269`, F1@0.5=`0.0100946372239747`
- `R5`: positives=`1152`, AUPRC=`0.0167191706001222`, AUROC=`0.8412106732678967`, precision@0.5=`0.0142237640936686`, recall@0.5=`0.2135416666666666`, F1@0.5=`0.0266710034151894`
- `R6`: positives=`0`, AUPRC=`nan`, AUROC=`nan`, precision@0.5=`0.0`, recall@0.5=`0.0`, F1@0.5=`0.0`
- `R7`: positives=`2376`, AUPRC=`0.1299806738632407`, AUROC=`0.8669042373094894`, precision@0.5=`0.0634395454218514`, recall@0.5=`0.7424242424242424`, F1@0.5=`0.1168908621032403`

## Warnings

- `aug/R6`: aug/R6 calibration positives below 10: 0

## Outputs

- `model_inventory_csv`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6g_august_training_audit/stage6g_model_inventory.csv`
- `metrics_by_region_split_csv`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6g_august_training_audit/stage6g_metrics_by_region_split.csv`
- `manifest_split_summary_csv`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6g_august_training_audit/stage6g_manifest_split_summary.csv`
- `no_test_selection_audit_csv`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6g_august_training_audit/stage6g_no_test_selection_audit_summary.csv`
- `warnings_csv`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6g_august_training_audit/stage6g_training_warnings.csv`
- `validation_report_json`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6g_august_training_audit/stage6g_training_audit_report.json`
- `reproducibility_stamp_json`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage6g_august_training_audit/stage6g_reproducibility_stamp.json`
- `doc`: `/home/ubuntu/wildfire_refactor/docs/stage6g_august_training_audit_report.md`
