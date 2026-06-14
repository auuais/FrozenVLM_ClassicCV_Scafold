param(
    [string]$HostName = "64.247.196.114",
    [int]$Port = 19827,
    [string]$User = "root",
    [string]$KeyPath = "$HOME\.ssh\id_ed25519",
    [string]$RemoteDir = "/workspace/measure_and_render",
    [string]$Model = "qwen3-vl-30b-a3b",
    [string]$ModelCache = "output/vlm/cache/Qwen_Qwen3-VL-30B-A3B-Instruct",
    [string]$LocalBackupDir = "",
    [int]$IntervalSeconds = 1800,
    [switch]$Loop,
    [switch]$Resume,
    [switch]$ForceBackup,
    [switch]$SkipLora
)

$ErrorActionPreference = "Stop"

if (-not $LocalBackupDir) {
    $LocalBackupDir = Join-Path (Split-Path -Parent $PSScriptRoot) "cloud_backups"
}

$SafeModel = $Model -replace "[:/]", "_"
$BackupPrefix = "interim_30b"
$Remote = "$User@$HostName"
$SshBaseArgs = @(
    "-i", $KeyPath,
    "-p", "$Port",
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=15",
    "-o", "StrictHostKeyChecking=accept-new"
)
$ScpBaseArgs = @(
    "-i", $KeyPath,
    "-P", "$Port",
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=15",
    "-o", "StrictHostKeyChecking=accept-new"
)

function Invoke-RemoteScript {
    param([Parameter(Mandatory = $true)][string]$Script)
    $encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($Script))
    & ssh @SshBaseArgs $Remote "echo $encoded | base64 -d | bash"
    if ($LASTEXITCODE -ne 0) {
        throw "Remote SSH command failed with exit code $LASTEXITCODE"
    }
}

function Get-RemoteStatus {
    $script = @"
set -euo pipefail
cd "$RemoteDir"
echo "DATE=`$(date -Is)"
echo "HOST=`$(hostname)"
echo "MODEL=$Model"
echo "PROGRESS=`$(grep -o '^\[[0-9]*/[0-9]*\]' "cloud/log_$SafeModel.txt" 2>/dev/null | tail -1 || true)"
echo "LOG_MTIME=`$(stat -c '%y' "cloud/log_$SafeModel.txt" 2>/dev/null || true)"
echo "RUNNING_BEGIN"
pgrep -af "run_rung.sh $Model|--model $Model" | grep -v "pgrep" || true
echo "RUNNING_END"
echo "GPU_BEGIN"
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader,nounits || true
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null || true
echo "GPU_END"
"@
    Invoke-RemoteScript $script
}

function New-RemoteBackup {
    New-Item -ItemType Directory -Force -Path $LocalBackupDir | Out-Null

    $script = @"
set -euo pipefail
cd "$RemoteDir"
TS=`$(date -u +%Y%m%dT%H%M%SZ)
ZIP="cloud/${BackupPrefix}_`$TS.zip"
paths=()
for p in output/vlm/*.csv "$ModelCache" cloud/log_* cloud/nohup_30b.log; do
  if [ -e "`$p" ]; then paths+=("`$p"); fi
done
if [ `${#paths[@]} -eq 0 ]; then
  echo "No backup paths found" >&2
  exit 2
fi
rm -f "`$ZIP"
zip -r -q "`$ZIP" "`${paths[@]}"
echo "ZIP_PATH=$RemoteDir/`$ZIP"
echo "ZIP_SHA256=`$(sha256sum "`$ZIP" | awk '{print `$1}')"
echo "ZIP_SIZE=`$(stat -c '%s' "`$ZIP")"
echo "PROGRESS=`$(grep -o '^\[[0-9]*/[0-9]*\]' "cloud/log_$SafeModel.txt" 2>/dev/null | tail -1 || true)"
"@
    $output = Invoke-RemoteScript $script
    $output | ForEach-Object { Write-Host $_ }

    $zipLine = $output | Where-Object { $_ -like "ZIP_PATH=*" } | Select-Object -Last 1
    if (-not $zipLine) {
        throw "Remote backup did not report ZIP_PATH"
    }

    $remoteZip = $zipLine.Substring("ZIP_PATH=".Length)
    & scp @ScpBaseArgs "${Remote}:$remoteZip" $LocalBackupDir
    if ($LASTEXITCODE -ne 0) {
        throw "scp failed with exit code $LASTEXITCODE"
    }

    $localName = Split-Path -Leaf $remoteZip
    $localZip = Join-Path $LocalBackupDir $localName
    $latestZip = Join-Path $LocalBackupDir "${BackupPrefix}_latest.zip"
    Copy-Item -LiteralPath $localZip -Destination $latestZip -Force

    $item = Get-Item -LiteralPath $localZip
    Write-Host ("LOCAL_BACKUP={0} ({1} MB)" -f $item.FullName, [math]::Round($item.Length / 1MB, 2))
    Write-Host ("LOCAL_LATEST={0}" -f $latestZip)
}

function Test-RunIsActive {
    $script = @"
set -euo pipefail
cd "$RemoteDir"
if pgrep -af "run_rung.sh $Model|--model $Model" | grep -v "pgrep" >/dev/null; then
  echo "RUNNING=1"
else
  echo "RUNNING=0"
fi
"@
    $out = Invoke-RemoteScript $script
    return [bool]($out -contains "RUNNING=1")
}

function Test-RunIsComplete {
    $script = @"
set -euo pipefail
cd "$RemoteDir"
if grep -F "=== rung complete: $Model" "cloud/log_$SafeModel.txt" >/dev/null 2>&1; then
  echo "COMPLETE=1"
else
  echo "COMPLETE=0"
fi
"@
    $out = Invoke-RemoteScript $script
    return [bool]($out -contains "COMPLETE=1")
}

function Start-RemoteRun {
    $extra = ""
    if ($SkipLora) {
        $extra = " --skip-lora"
    }
    $script = @"
set -euo pipefail
cd "$RemoteDir"
if pgrep -af "run_rung.sh $Model|--model $Model" | grep -v "pgrep" >/dev/null; then
  echo "ALREADY_RUNNING=1"
  exit 0
fi
mkdir -p cloud
nohup bash cloud/run_rung.sh "$Model"$extra > cloud/nohup_30b.log 2>&1 < /dev/null &
echo "STARTED_PID=`$!"
"@
    Invoke-RemoteScript $script
}

function Invoke-MonitorOnce {
    Write-Host "===== monitor $(Get-Date -Format o) ====="
    Get-RemoteStatus

    $running = Test-RunIsActive
    $complete = Test-RunIsComplete
    if ($ForceBackup -or $running -or $complete) {
        New-RemoteBackup
    } else {
        Write-Host "BACKUP_SKIPPED=job_not_running_use_-ForceBackup_to_fetch_anyway"
    }

    if ($complete) {
        Write-Host "RESUME_SKIPPED=rung_complete"
    } elseif (-not $running -and $Resume) {
        Write-Host "RESUME=starting_remote_nohup_run"
        Start-RemoteRun
    } elseif ($running) {
        Write-Host "RESUME_SKIPPED=job_already_running"
    } else {
        Write-Host "RESUME_SKIPPED=use_-Resume_to_restart_if_dead"
    }
}

do {
    Invoke-MonitorOnce
    if ($Loop) {
        Write-Host "SLEEP_SECONDS=$IntervalSeconds"
        Start-Sleep -Seconds $IntervalSeconds
    }
} while ($Loop)
