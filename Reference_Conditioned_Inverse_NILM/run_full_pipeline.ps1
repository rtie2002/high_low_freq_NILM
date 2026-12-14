<##
Run the complete reference-conditioned pipeline:

    Stage 1 training
        -> Stage 1 validation/test diagnostics
        -> training-only reference bank
        -> Stage 2 training on validation
        -> final Stage 2 evaluation on validation and held-out houses

The Stage-2 test houses are not used until the Stage-2 checkpoint is selected.
This script uses the Python environment required by the training machine.
##>

param(
    [string]$Project = $PSScriptRoot,
    [string]$Python = 'C:\Users\PC\anaconda3\envs\nilm\python.exe',
    [string]$OriginalWorkspace = 'D:\Raymond\high_low_freq_NILM',
    [string]$DataPath = '',
    [ValidateSet('none', 'reference', 'id')]
    [string]$Conditioning = 'reference',
    [int]$Seed = 2026,
    [int]$Epochs = 150
)

$ErrorActionPreference = 'Stop'
Set-Location $Project

function Invoke-PipelineStep {
    param(
        [string]$Name,
        [string[]]$Arguments
    )

    Write-Host "`n========== $Name ==========" -ForegroundColor Cyan
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Name failed with exit code $LASTEXITCODE"
    }
}

if (-not (Test-Path $Python)) {
    throw "Python executable not found: $Python"
}

$stage1 = Join-Path $Project 'stage1'
$stage2 = Join-Path $Project 'stage2'
$referenceRoot = Join-Path $Project 'dataset\appliance_waveform reference'

if (-not $DataPath) {
    $DataPath = Join-Path $OriginalWorkspace 'multi_appliances_NILM\datasets\mixed_ukdale_refit_5w_all_house_split'
}
if (-not (Test-Path $DataPath)) {
    throw "Stage-2 dataset not found: $DataPath. Pass -DataPath explicitly."
}

# ---------------------------------------------------------------------------
# 1. Stage 1: train the appliance reference encoder.
# ---------------------------------------------------------------------------
Invoke-PipelineStep 'Stage 1 data check' @(
    (Join-Path $stage1 'training.py'), '--check-data-only'
)

Invoke-PipelineStep 'Stage 1 training' @(
    (Join-Path $stage1 'training.py')
)

$stage1Checkpoint = Get-ChildItem (Join-Path $Project 'results\stage1') -Filter 'best.pt' -Recurse |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1
if (-not $stage1Checkpoint) {
    throw 'Stage 1 finished but no best.pt was found under results\stage1.'
}
$stage1Checkpoint = $stage1Checkpoint.FullName
Write-Host "Stage 1 checkpoint: $stage1Checkpoint" -ForegroundColor Green

Invoke-PipelineStep 'Stage 1 validation diagnostics' @(
    (Join-Path $stage1 'evaluate_embeddings.py'),
    '--checkpoint', $stage1Checkpoint,
    '--split', 'validation'
)

Invoke-PipelineStep 'Stage 1 test diagnostics' @(
    (Join-Path $stage1 'evaluate_embeddings.py'),
    '--checkpoint', $stage1Checkpoint,
    '--split', 'test'
)

# ---------------------------------------------------------------------------
# 2. Stage 1.5: freeze five training-house reference vectors.
# ---------------------------------------------------------------------------
$bank = Join-Path $stage2 'runs\fixed_reference_bank.pt'
Invoke-PipelineStep 'Build Stage 1 reference bank' @(
    (Join-Path $stage1 'build_reference_bank.py'),
    '--checkpoint', $stage1Checkpoint,
    '--reference-root', $referenceRoot,
    '--output', $bank
)
Write-Host "Reference bank: $bank" -ForegroundColor Green

# ---------------------------------------------------------------------------
# 3. Stage 2: train on training houses and select a checkpoint on validation.
# ---------------------------------------------------------------------------
$runTag = Get-Date -Format 'yyyyMMdd_HHmmss'
$runDir = Join-Path $stage2 "runs\pipeline_${runTag}_${Conditioning}"
$stage2Arguments = @(
    (Join-Path $stage2 'main.py'),
    '--mode', 'train_evaluate',
    '--conditioning', $Conditioning,
    '--data-path', $DataPath,
    '--run-dir', $runDir,
    '--seed', $Seed,
    '--epochs', $Epochs,
    '--skip-training-plots',
    '--eval-splits', 'validation'
)
if ($Conditioning -eq 'reference') {
    $stage2Arguments += @('--reference-bank', $bank)
}
Invoke-PipelineStep 'Stage 2 training and validation selection' $stage2Arguments

$stage2Checkpoint = Join-Path $runDir 'best.pt'
if (-not (Test-Path $stage2Checkpoint)) {
    throw "Stage 2 finished but no checkpoint was found: $stage2Checkpoint"
}

# ---------------------------------------------------------------------------
# 4. Stage 2 final evaluation.  Test is touched only after validation choice.
# ---------------------------------------------------------------------------
$evaluationArguments = @(
    (Join-Path $stage2 'main.py'),
    '--mode', 'evaluate',
    '--conditioning', $Conditioning,
    '--reference-bank', $bank,
    '--data-path', $DataPath,
    '--run-dir', $runDir,
    '--checkpoint', $stage2Checkpoint,
    '--eval-splits', 'validation', 'refit_house20', 'ukdale_house2'
)
if ($Conditioning -ne 'reference') {
    $evaluationArguments = $evaluationArguments | Where-Object { $_ -ne '--reference-bank' -and $_ -ne $bank }
}
Invoke-PipelineStep 'Stage 2 final evaluation' $evaluationArguments

Write-Host "`nPipeline completed." -ForegroundColor Green
Write-Host "Stage 1 checkpoint: $stage1Checkpoint"
Write-Host "Reference bank:     $bank"
Write-Host "Stage 2 run:        $runDir"
Write-Host "Stage 2 checkpoint: $stage2Checkpoint"
