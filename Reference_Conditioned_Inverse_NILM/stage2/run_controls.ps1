# Run the two matched Stage-2 controls on the training machine.
# Start this script through a Windows Scheduled Task so it survives SSH logout.
param(
    [string]$Workspace = 'D:\Raymond\high_low_freq_NILM_reference_experiment',
    [string]$OriginalWorkspace = 'D:\Raymond\high_low_freq_NILM'
)

$project = Join-Path $Workspace 'Reference_Conditioned_Inverse_NILM'
$stage2 = Join-Path $project 'stage2'
$python = 'C:\Users\PC\anaconda3\envs\nilm\python.exe'
$entry = Join-Path $stage2 'main.py'
$data = Join-Path $OriginalWorkspace 'multi_appliances_NILM\datasets\mixed_ukdale_refit_5w_all_house_split'
$bank = Join-Path $stage2 'runs\fixed_reference_bank.pt'
$logDir = Join-Path $stage2 'runs\_logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
Set-Location $stage2

foreach ($mode in @('reference', 'id')) {
    $run = Join-Path $stage2 "runs\controlled_20261214_$mode"
    $stdout = Join-Path $logDir "controlled_20261214_$mode.stdout.log"
    $stderr = Join-Path $logDir "controlled_20261214_$mode.stderr.log"
    $exitFile = Join-Path $logDir "controlled_20261214_$mode.exit.txt"
    $arguments = @(
        $entry, '--mode', 'train_evaluate', '--conditioning', $mode,
        '--data-path', $data, '--run-dir', $run, '--seed', '2026',
        '--skip-training-plots', '--eval-splits', 'validation'
    )
    if ($mode -eq 'reference') { $arguments += @('--reference-bank', $bank) }
    & $python @arguments 1> $stdout 2> $stderr
    $code = $LASTEXITCODE
    $code | Set-Content -LiteralPath $exitFile
    if ($code -ne 0) { throw "$mode failed with exit code $code. See $stderr" }
}
