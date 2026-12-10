# PLAN S3.4a (tasks.md 2026-12-03): lighter online SOC on fit-1, every run of step 2b, unattended.
# Chains the commands written in tasks.md; uses modnet_part2.py's --soc-every / --soc-params / --amp.
# Run it IN THE SAME PowerShell session where Mat-ltt is active (a new `powershell -File`
# process re-runs the conda profile hook and falls back to the base environment):
#     conda activate Mat-ltt
#     cd D:\Bach_Khoa\Thac_si\RVM-TTT\tier_a
#     Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
#     .\run_s34a.ps1
# The script stops at once if this python cannot import numpy, cv2 and torch.
# Everything printed goes to $D\s34a_run_log.txt; each step's start, end, minutes and exit code
# go to $D\s34a_summary.txt. A failed step is recorded and the script moves on to the next one.
# GPU clocks: leave them UNLOCKED for these runs (accuracy runs).

$D = "D:\Bach_Khoa\Thac_si\Dataset"
$MODNET = "D:\Bach_Khoa\Thac_si\MODNet"
$Summary = Join-Path $D "s34a_summary.txt"

$py = (Get-Command python).Source
& python -c "import numpy, cv2, torch; assert torch.cuda.is_available(), 'no CUDA'"
if ($LASTEXITCODE -ne 0) {
    Write-Host "STOP: $py is not the Mat-ltt python (or CUDA is unavailable). Run 'conda activate Mat-ltt' in THIS window, then .\run_s34a.ps1"
    exit 1
}
Write-Host "python: $py"
Start-Transcript -Path (Join-Path $D "s34a_run_log.txt") -Append | Out-Null
"PLAN S3.4a started $(Get-Date -Format s); python $py" | Out-File $Summary -Encoding utf8

function Step($name, [string[]]$cmd) {
    $t0 = Get-Date
    Write-Host "`n===== $name  ($($t0.ToString('s'))) =====`n$($cmd -join ' ')"
    & python @cmd
    $code = $LASTEXITCODE
    $min = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    $line = "{0,-34} exit {1}  {2,7} min  ended {3}" -f $name, $code, $min, (Get-Date -Format s)
    Write-Host $line
    $line | Out-File $Summary -Append -Encoding utf8
}

# fit-1 = ft0dec. Each variant: base (stock arm, the reference) + online SOC, on Tier A and H blur,
# then Task-1 rescoring. Prediction folders get the variant suffix (_k5, _k10, _df, _bf16).
$ckpt = "$D\modnet_ft0_dec\ft0_modnet.pth"
$variants = @(@{name = "k5"; flags = @("--soc-every", "5")},
              @{name = "k10"; flags = @("--soc-every", "10")},
              @{name = "df"; flags = @("--soc-params", "detail_fusion")},
              @{name = "bf16"; flags = @("--amp", "bf16")})
foreach ($v in $variants) {
    foreach ($tier in @("tier_a", "tier_h")) {
        $out = "$D\$($tier)_modnet2_ft0dec_$($v.name)_blur.json"
        Step "S3.4a $($v.name) $tier" (@("modnet_part2.py", "--mode", "ladder", "--modnet-repo", $MODNET,
            "--base", $ckpt, "--spectrum", "$D\$($tier)_capture\blur", "--arms", "stock,soc_online",
            "--lr", "3e-5", "--tag", "ft0dec", "--out", $out) + $v.flags)
        Step "S3.4a $($v.name) $tier rescore" @("rescore_blur.py", "--json", $out)
    }
}

"PLAN S3.4a finished $(Get-Date -Format s)" | Out-File $Summary -Append -Encoding utf8
Stop-Transcript | Out-Null
Write-Host "`nDone. Summary: $Summary"
