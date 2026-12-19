# APA Offline End-to-End Demo (Windows PowerShell)
$ErrorActionPreference = "Stop"
Write-Host "=== APA Offline Demo ===" -ForegroundColor Cyan

apa templates
apa sweep configs/apa_sweep.yaml --dry-run
apa io-bench --payload-mb 16 --checkpoint-gb 8
apa optimize --traces data/apa_traces_sample.csv --gpu-type RTX_4090 --region us-east
apa simulate --traces data/apa_traces_sample.csv --target-hours 24 --export-dir apa_reports
apa test-offline --job-file configs/apa_job.yaml --set JOB_NAME=apa-demo-run

Write-Host "`nAll offline checks complete! Launch dashboard with: apa dashboard" -ForegroundColor Green
