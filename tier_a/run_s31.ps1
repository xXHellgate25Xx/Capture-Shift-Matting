# PLAN S3.1a + S3.1b (tasks.md 2026-12-03): every run of step 1, in order, unattended.
# No code change is involved; this only chains the commands written in tasks.md.
# Run it IN THE SAME PowerShell session where Mat-ltt is active (a new `powershell -File`
# process re-runs the conda profile hook and falls back to the base environment):
#     conda activate Mat-ltt
#     cd D:\Bach_Khoa\Thac_si\RVM-TTT\tier_a
#     Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
#     .\run_s31.ps1
# The script stops at once if this python cannot import numpy, cv2 and torch.
# Everything printed goes to $D\s31_run_log.txt; each step's start, end, minutes and exit code
# go to $D\s31_summary.txt. A failed step is recorded and the script moves on to the next one.
# GPU clocks: leave them UNLOCKED for these runs (accuracy runs).

$D = "D:\Bach_Khoa\Thac_si\Dataset"
$MODNET = "D:\Bach_Khoa\Thac_si\MODNet"
$Summary = Join-Path $D "s31_summary.txt"

$py = (Get-Command python).Source
& python -c "import numpy, cv2, torch; assert torch.cuda.is_available(), 'no CUDA'"
if ($LASTEXITCODE -ne 0) {
    Write-Host "STOP: $py is not the Mat-ltt python (or CUDA is unavailable). Run 'conda activate Mat-ltt' in THIS window, then .\run_s31.ps1"
    exit 1
}
Write-Host "python: $py"
Start-Transcript -Path (Join-Path $D "s31_run_log.txt") -Append | Out-Null
"PLAN S3.1 step 1 started $(Get-Date -Format s); python $py" | Out-File $Summary -Encoding utf8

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

# ---- S3.1a: Pixel-TTT on stock MobileNetV3, ladder H (~30 min)
Step "S3.1a pixel H" @("run_arms.py", "--spectrum", "$D\tier_h_capture\blur", "--truth", "$D\tier_h_sd",
    "--ttt-checkpoint", "$D\ttt_run_pixel\ttt_step18000.pth", "--graft-point", "decode4_pixel",
    "--inner-lr", "0.15", "--inner-loss", "mse", "--seed", "0", "--pred-tag", "q_pixel",
    "--configs", "stock,capacity,arm2,arm6a_ascent,arm6b_shuffled,arm6c_stats,arm6e_random,arm6d_zero",
    "--out", "$D\tier_h_q_pixel_blur.json")
Step "S3.1a pixel H rescore" @("rescore_blur.py", "--json", "$D\tier_h_q_pixel_blur.json")

# ---- S3.1b: online SOC on fit-2 (ft0s1) and fit-3 (ft0lr3)
$bases = @(@{tag = "ft0s1"; ckpt = "$D\modnet_ft0_s1\ft0_modnet.pth"},
           @{tag = "ft0lr3"; ckpt = "$D\modnet_ft0_lr3\ft0_modnet.pth"})
# Tier A noise and JPEG: all four arms (~1.7 h each)
foreach ($b in $bases) {
    foreach ($cond in @("noise", "jpeg")) {
        Step "S3.1b $($b.tag) A $cond" @("modnet_part2.py", "--mode", "ladder", "--modnet-repo", $MODNET,
            "--base", $b.ckpt, "--spectrum", "$D\tier_a_capture\$cond",
            "--arms", "stock,soc_online,ascent,random", "--lr", "3e-5", "--tag", $b.tag,
            "--out", "$D\tier_a_modnet2_$($b.tag)_$cond.json")
    }
}
# Blur, Tier A and H: the missing ascent arm (stock re-run = reproduction check), then Task 1
foreach ($b in $bases) {
    foreach ($tier in @("tier_a", "tier_h")) {
        $out = "$D\$($tier)_modnet2_$($b.tag)_blur_ascent.json"
        Step "S3.1b $($b.tag) $tier blur ascent" @("modnet_part2.py", "--mode", "ladder",
            "--modnet-repo", $MODNET, "--base", $b.ckpt, "--spectrum", "$D\$($tier)_capture\blur",
            "--arms", "stock,ascent", "--lr", "3e-5", "--tag", $b.tag, "--out", $out)
        Step "S3.1b $($b.tag) $tier rescore" @("rescore_blur.py", "--json", $out)
    }
}

"PLAN S3.1 step 1 finished $(Get-Date -Format s)" | Out-File $Summary -Append -Encoding utf8
Stop-Transcript | Out-Null
Write-Host "`nDone. Summary: $Summary"
