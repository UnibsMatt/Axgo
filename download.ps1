$ErrorActionPreference = 'Stop'

$url = 'https://www.kaggle.com/api/v1/datasets/download/niteshfre/chessman-image-dataset'
$outDir = Join-Path $env:USERPROFILE 'Downloads'
$outFile = Join-Path $outDir 'chessman-image-dataset.zip'

New-Item -ItemType Directory -Force -Path $outDir | Out-Null

# Disable the progress bar: it makes Invoke-WebRequest very slow on Windows PowerShell 5.1
$ProgressPreference = 'SilentlyContinue'
Invoke-WebRequest -Uri $url -OutFile $outFile -UseBasicParsing

Write-Host "Downloaded to $outFile"
