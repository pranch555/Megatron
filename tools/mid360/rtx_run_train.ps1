# The long run on this GPU now, with the 200-iteration check on the CPU beside it. 64 envs on this GPU took
# 19.7 s an iteration, 66 minutes for the check, because launching work on the GPU has a fixed cost per step.
# If the check fails, this stops the long run and says so in STATUS.txt.
$Repo = "C:\Megatron_mid360"
$Run  = "C:\Megatron_mid360_runs"
$Py   = "C:\Users\user\AppData\Local\Programs\Python\Python312\python.exe"
$Status = "$Run\STATUS.txt"
$env:Path = "C:\Program Files\Git\cmd;" + $env:Path
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:TANK_LOG_ROOT = "$Run\logs\tank_v2_mid360"
Add-Type -Name P -Namespace W -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[void][W.P]::SetThreadExecutionState([uint32]2147483649)
function Say($m) { Add-Content -Path $Status -Value ("{0:yyyy-MM-dd HH:mm:ss}  {1}" -f (Get-Date), $m) }
Set-Location $Repo
Say "gate 3 moved to the CPU, beside the long run. 64 envs on this GPU ran 19.7 s an iteration."
$env:OMP_NUM_THREADS = "4"; $env:MKL_NUM_THREADS = "4"
$san = Start-Process -FilePath $Py -ArgumentList "train_v2.py --num_envs 64 --max_iterations 200 --max_level 4 --gimbal off --device cpu --log_root $Run\logs\gates_cpu" -WorkingDirectory $Repo -RedirectStandardOutput "$Run\gate3_cpu.log" -RedirectStandardError "$Run\gate3_cpu.err" -WindowStyle Hidden -PassThru
$h1 = $san.Handle
Remove-Item Env:OMP_NUM_THREADS; Remove-Item Env:MKL_NUM_THREADS
$tr = Start-Process -FilePath $Py -ArgumentList "train_v2.py --num_envs 4096 --max_iterations 2000 --max_level 4 --gimbal off --log_root $Run\logs\tank_v2_mid360" -WorkingDirectory $Repo -RedirectStandardOutput "$Run\train.log" -RedirectStandardError "$Run\train.err" -WindowStyle Hidden -PassThru
$h2 = $tr.Handle
Say "TRAINING STARTED: 4096 envs, 2000 iterations, level ceiling 4, gimbal off, pid $($tr.Id)"
$graded = $false
while (-not $tr.HasExited) {
    Start-Sleep -Seconds 30
    if (-not $graded -and $san.HasExited) {
        $graded = $true
        if ($san.ExitCode -ne 0) {
            Say "STOP: gate 3 crashed on the CPU, rc $($san.ExitCode), see gate3_cpu.log and gate3_cpu.err. Long run stopped."
            Stop-Process -Id $tr.Id -Force; exit 1
        }
        cmd /c "`"$Py`" $Run\grade_gate3.py $Run\logs\gates_cpu > `"$Run\gate3_grade.log`" 2>&1"
        if ($LASTEXITCODE -ne 0) {
            Say "STOP: gate 3 did not pass, see gate3_grade.log. Long run stopped."
            Stop-Process -Id $tr.Id -Force; exit 1
        }
        Say "gate 3 ok  200 iterations on 64 envs, on the CPU: $((Get-Content $Run\gate3_grade.log | Select-Object -Last 1))"
    }
}
if ($tr.ExitCode -ne 0) { Say "TRAINING STOPPED: rc $($tr.ExitCode). See train.log and train.err. Checkpoints every 100 iterations in logs\tank_v2_mid360, resume with --resume_ckpt."; exit 1 }
Say "TRAINING FINISHED"
