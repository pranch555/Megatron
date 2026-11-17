# PHASE 2 of the Mid-360 retrain on the RTX laptop (CLAUDE.md 49): resume phase 1's model_1999
# (2026-11-05_21-37-48), level ceiling 7 (moving obstacles and maps that lie), 1500 more iterations.
#
#   powershell -ExecutionPolicy Bypass -File tools\mid360\rtx_run_phase2.ps1 -Commit <sha>
#
# It runs from a CLEAN COPY pinned to one commit, as phase 1 did, so editing the working tree cannot
# change a run in progress; it refuses to start if that copy is at another commit or has changes.
# The 200-iteration check runs on the CPU beside the long run (64 envs on this GPU ran 19.7 s an
# iteration) and is graded by tools\mid360\grade_phase2_check.py; a failed check stops the long run.
# A minute after the start it applies the fast-cores fix itself (CLAUDE.md 43: 1,400 steps/s on the
# slow cores, 4,000 on the fast ones). Read STATUS_phase2.txt; train_phase2.log has the iterations.
param(
    [Parameter(Mandatory = $true)][string]$Commit,
    [string]$Repo = "C:\Megatron_mid360",
    [string]$Run = "C:\Megatron_mid360_runs",
    [int]$Iterations = 1500,
    [int]$StartLevel = 4
)
$Py = "C:\Users\user\AppData\Local\Programs\Python\Python312\python.exe"
$Status = "$Run\STATUS_phase2.txt"
$Ckpt = "checkpoints\2026-11-05_21-37-48\model_1999.pt"
$env:Path = "C:\Program Files\Git\cmd;" + $env:Path
$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUNBUFFERED = "1"
Add-Type -Name P -Namespace W -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[void][W.P]::SetThreadExecutionState([uint32]2147483649)
function Say($m) { Add-Content -Path $Status -Value ("{0:yyyy-MM-dd HH:mm:ss}  {1}" -f (Get-Date), $m) }

Set-Location $Repo
$head = (git rev-parse HEAD).Trim()
if (-not $head.StartsWith($Commit)) {
    Say "STOP: $Repo is at $head, not $Commit. Run: git -C $Repo fetch; git -C $Repo checkout $Commit"; exit 1
}
if (git status --porcelain --untracked-files=no) { Say "STOP: $Repo has local changes; it must be a clean copy"; exit 1 }
if (-not (Test-Path "$Repo\$Ckpt")) { Say "STOP: no $Ckpt in $Repo"; exit 1 }

$Common = "--resume_ckpt $Ckpt --start_level $StartLevel --max_level 7 --gimbal off"
Say "phase 2 at $head: resume $Ckpt, start level $StartLevel, ceiling 7, $Iterations more iterations"

$env:OMP_NUM_THREADS = "4"; $env:MKL_NUM_THREADS = "4"
$chk = Start-Process -FilePath $Py -ArgumentList "train_v2.py --num_envs 64 --max_iterations 200 $Common --device cpu --log_root $Run\logs\phase2_check_cpu" -WorkingDirectory $Repo -RedirectStandardOutput "$Run\phase2_check.log" -RedirectStandardError "$Run\phase2_check.err" -WindowStyle Hidden -PassThru
$h1 = $chk.Handle
Remove-Item Env:OMP_NUM_THREADS; Remove-Item Env:MKL_NUM_THREADS
$tr = Start-Process -FilePath $Py -ArgumentList "train_v2.py --num_envs 4096 --max_iterations $Iterations $Common --log_root $Run\logs\tank_v2_mid360_phase2" -WorkingDirectory $Repo -RedirectStandardOutput "$Run\train_phase2.log" -RedirectStandardError "$Run\train_phase2.err" -WindowStyle Hidden -PassThru
$h2 = $tr.Handle
Say "TRAINING STARTED: 4096 envs, pid $($tr.Id); the 200-iteration check on the CPU, pid $($chk.Id)"

Start-Sleep -Seconds 60
& "$Repo\tools\mid360\rtx_fast_cores.ps1" | ForEach-Object { Say "fast cores: $_" }

$graded = $false
while (-not $tr.HasExited) {
    Start-Sleep -Seconds 30
    if (-not $graded -and $chk.HasExited) {
        $graded = $true
        if ($chk.ExitCode -ne 0) {
            Say "STOP: the check crashed, rc $($chk.ExitCode), see phase2_check.log and .err. Long run stopped."
            Stop-Process -Id $tr.Id -Force; exit 1
        }
        cmd /c "`"$Py`" $Repo\tools\mid360\grade_phase2_check.py $Run\logs\phase2_check_cpu > `"$Run\phase2_check_grade.log`" 2>&1"
        if ($LASTEXITCODE -ne 0) {
            Say "STOP: the check did not pass, see phase2_check_grade.log. Long run stopped."
            Stop-Process -Id $tr.Id -Force; exit 1
        }
        Say "check ok: $((Get-Content $Run\phase2_check_grade.log | Select-Object -Last 1))"
    }
}
if ($tr.ExitCode -ne 0) { Say "TRAINING STOPPED: rc $($tr.ExitCode). See train_phase2.log and .err. Checkpoints every 100 iterations in logs\tank_v2_mid360_phase2; resume with --resume_ckpt and --start_level from the last Curriculum / mean_level."; exit 1 }
Say "TRAINING FINISHED"
