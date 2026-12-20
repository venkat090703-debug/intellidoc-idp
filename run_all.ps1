# Rebuild everything: dataset -> classifier -> NER fine-tuning -> tests -> evaluation
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
& $py -m scripts.generate_dataset --train 1200 --eval 48
& $py -m scripts.train_classifier
& $py -m scripts.train_transformer_ner --epochs 3
& .\run_tests.ps1
& $py -m scripts.evaluate
