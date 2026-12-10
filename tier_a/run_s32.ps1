# PLAN S3.2 (tasks.md 2026-12-03/05): Part I on all 114 Tier-A evaluation clips, unattended.
# Run it IN THE SAME PowerShell session where Mat-ltt is active:
#     conda activate Mat-ltt
#     cd D:\Bach_Khoa\Thac_si\RVM-TTT\tier_a
#     Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
#     .\run_s32.ps1
# Builds Dataset\full_capture (blur, noise, jpeg, jpeg420; 114 clips x L0-L4, the calibrated
# levels of capture_levels.json, unchanged), then runs the six stock models on every ladder and
# rescores blur against the blurred alpha. The 24 Tier-A clips are a subset with identical
# degradations, so their results must match tier_a_* exactly (checked in the analysis).
# Log: $D\s32_run_log.txt; per-step summary: $D\s32_summary.txt. GPU clocks: UNLOCKED.

$D = "D:\Bach_Khoa\Thac_si\Dataset"
$T = "D:\Bach_Khoa\Thac_si"
$F = "$D\full_capture"
$Summary = Join-Path $D "s32_summary.txt"

$py = (Get-Command python).Source
& python -c "import numpy, cv2, torch; assert torch.cuda.is_available(), 'no CUDA'"
if ($LASTEXITCODE -ne 0) { Write-Host "STOP: not the Mat-ltt python, or no CUDA."; exit 1 }
Start-Transcript -Path (Join-Path $D "s32_run_log.txt") -Append | Out-Null
"PLAN S3.2 started $(Get-Date -Format s); python $py" | Out-File $Summary -Encoding utf8

function Step($name, [string[]]$cmd) {
    $t0 = Get-Date
    Write-Host "`n===== $name  ($($t0.ToString('s'))) =====`n$($cmd -join ' ')"
    & python @cmd | Out-Host          # shown and logged, never returned as the function value
    $code = $LASTEXITCODE
    $min = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    $line = "{0,-34} exit {1}  {2,7} min  ended {3}" -f $name, $code, $min, (Get-Date -Format s)
    Write-Host $line
    $line | Out-File $Summary -Append -Encoding utf8
    return $code
}

# ---- build the four ladders on all 114 evaluation clips
$c = Step "apply 114 clips" @("apply_capture_shift.py", "--mode", "apply", "--spectrum", "$D\tier_a_sd",
    "--out", $F, "--conditions", "blur,noise,jpeg,jpeg420", "--levels", "capture_levels.json",
    "--eval-clips", "0")
if ($c -ne 0) { "STOP: ladder build failed" | Out-File $Summary -Append -Encoding utf8; Stop-Transcript | Out-Null; exit 1 }

$models = @(
    @{n = "rvm";      a = @("--model", "rvm")},
    @{n = "rvmr50";   a = @("--model", "rvm", "--rvm-ckpt", "$T\RVM-TTT\rvm_resnet50.pth", "--rvm-variant", "resnet50", "--pred-suffix", "_r50")},
    @{n = "modnet";   a = @("--model", "modnet", "--modnet-repo", "$T\MODNet", "--modnet-ckpt", "$T\MODNet\pretrained\modnet_webcam_portrait_matting.ckpt")},
    @{n = "vmformer"; a = @("--model", "vmformer", "--repo", "$T\VMFormer", "--ckpt", "$T\VMFormer\pretrained\512x288_mv3_vmformer.pth")},
    @{n = "bgmv2";    a = @("--model", "bgmv2", "--repo", "$T\BackgroundMattingV2", "--ckpt", "$T\BackgroundMattingV2\pretrained\pytorch_mobilenetv2.pth")},
    @{n = "matanyone_t50"; a = @("--model", "matanyone", "--repo", "$T\MatAnyone", "--ckpt", "$T\MatAnyone\pretrained_models\matanyone.pth", "--mask-thresh", "50", "--pred-suffix", "_t50")}
)
foreach ($cond in @("blur", "noise", "jpeg", "jpeg420")) {
    foreach ($m in $models) {
        $out = "$D\full_stock_$($m.n)_$cond.json"
        Step "$cond $($m.n)" (@("run_stock_models.py", "--spectrum", "$F\$cond", "--truth", "$D\tier_a_sd",
            "--out", $out) + $m.a) | Out-Null
        if ($cond -eq "blur") { Step "$cond $($m.n) rescore" @("rescore_blur.py", "--json", $out) | Out-Null }
    }
}

"PLAN S3.2 finished $(Get-Date -Format s)" | Out-File $Summary -Append -Encoding utf8
Stop-Transcript | Out-Null
Write-Host "`nDone. Summary: $Summary"
