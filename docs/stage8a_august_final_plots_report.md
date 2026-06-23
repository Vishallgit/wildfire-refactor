# Stage 8A August Final Plots Report

Generated at UTC: `2026-06-21T05:08:54.183935+00:00`
Status: `PASS`

Stage 8A renders final August visual review plots from fixed Stage 7 scores and the frozen Stage 7A policy.
It does not train models, rebuild Stage 3/4/5 data, or select/change thresholds/top-K.

## Outputs
- `visual_inventory_csv`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage8a_august_final_visual_review/stage8a_visual_inventory.csv`
- `metrics_by_year_csv`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage8a_august_final_visual_review/metrics/stage8a_metrics_by_year.csv`
- `metrics_by_region_csv`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage8a_august_final_visual_review/metrics/stage8a_metrics_by_region.csv`
- `orientation_audit_json`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage8a_august_final_visual_review/audits/stage8a_orientation_audit.json`
- `coverage_audit_json`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage8a_august_final_visual_review/audits/stage8a_score_coverage_audit.json`
- `no_test_selection_audit_json`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage8a_august_final_visual_review/audits/stage8a_no_test_selection_audit.json`
- `validation_report_json`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage8a_august_final_visual_review/stage8a_validation_report.json`
- `reproducibility_stamp_json`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage8a_august_final_visual_review/stage8a_reproducibility_stamp.json`
- `plots_dir`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage8a_august_final_visual_review/plots`
- `contact_sheets_dir`: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/stage8a_august_final_visual_review/contact_sheets`
- `doc`: `/home/ubuntu/wildfire_refactor/docs/stage8a_august_final_plots_report.md`

## Year Metrics

- `2019`: alerts=`31153`, TP=`2338`, precision=`0.075048951946843`, recall=`0.30726770929162833`, f1=`0.12063361023682989`
- `2020`: alerts=`29910`, TP=`2130`, precision=`0.0712136409227683`, recall=`0.4750223015165031`, f1=`0.12385881258359015`
- `2021`: alerts=`33784`, TP=`3414`, precision=`0.10105375325597916`, recall=`0.36450992953235106`, f1=`0.15823870220162226`
- `2022`: alerts=`33164`, TP=`3965`, precision=`0.11955735134483174`, recall=`0.35408108590819787`, f1=`0.17875659348090708`
