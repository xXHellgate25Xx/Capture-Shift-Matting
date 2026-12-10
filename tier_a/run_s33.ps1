# PLAN S3.3 + addendum (tasks.md 2026-12-04): H.264 ladders on H, then every run, unattended.
# Run it IN THE SAME PowerShell session where Mat-ltt is active and ffmpeg is on PATH:
#     conda activate Mat-ltt
#     cd D:\Bach_Khoa\Thac_si\RVM-TTT\tier_a
#     Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
#     .\run_s33.ps1
# Everything printed goes to $D\s33_run_log.txt; each step's start, end, minutes and exit code
# go to $D\s33_summary.txt. A failed step is recorded and the script moves on, except the
# ladder build: without it nothing else can run. GPU clocks: UNLOCKED (accuracy runs).

$D = "D:\Bach_Khoa\Thac_si\Dataset"
$T = "D:\Bach_Khoa\Thac_si"
$Summary = Join-Path $D "s33_summary.txt"

$py = (Get-Command python).Source
& python -c "import numpy, cv2, torch; assert torch.cuda.is_available(), 'no CUDA'"
if ($LASTEXITCODE -ne 0) { Write-Host "STOP: not the Mat-ltt python, or no CUDA."; exit 1 }
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue) -and -not $env:FFMPEG) {
    Write-Host "STOP: ffmpeg is not on PATH and FFMPEG is not set."; exit 1 }
Start-Transcript -Path (Join-Path $D "s33_run_log.txt") -Append | Out-Null
"PLAN S3.3 started $(Get-Date -Format s); python $py" | Out-File $Summary -Encoding utf8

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

# ---- 3c: build both ladders on H (one clip per foreground, 24 subjects x L0-L4)
$c = Step "3c apply h264 + h264_420 on H" @("apply_capture_shift.py", "--mode", "apply",
    "--spectrum", "$D\tier_h_sd", "--out", "$D\tier_h_capture", "--conditions", "h264,h264_420",
    "--levels", "capture_levels_h264.json", "--select", "one-per-foreground")
if ($c -ne 0) { "STOP: ladder build failed" | Out-File $Summary -Append -Encoding utf8; Stop-Transcript | Out-Null; exit 1 }

foreach ($cond in @("h264", "h264_420")) {
    $S = "$D\tier_h_capture\$cond"
    # Part I: the stock models (RVM MobileNetV3's stock comes from the GRU-TTT run below)
    Step "$cond rvm r50" @("run_stock_models.py", "--model", "rvm", "--spectrum", $S, "--truth", "$D\tier_h_sd",
        "--rvm-ckpt", "$T\RVM-TTT\rvm_resnet50.pth", "--rvm-variant", "resnet50", "--pred-suffix", "_r50",
        "--out", "$D\tier_h_stock_rvmr50_$cond.json") | Out-Null
    Step "$cond modnet" @("run_stock_models.py", "--model", "modnet", "--spectrum", $S, "--truth", "$D\tier_h_sd",
        "--modnet-repo", "$T\MODNet", "--modnet-ckpt", "$T\MODNet\pretrained\modnet_webcam_portrait_matting.ckpt",
        "--out", "$D\tier_h_stock_modnet_$cond.json") | Out-Null
    Step "$cond vmformer" @("run_stock_models.py", "--model", "vmformer", "--spectrum", $S, "--truth", "$D\tier_h_sd",
        "--repo", "$T\VMFormer", "--ckpt", "$T\VMFormer\pretrained\512x288_mv3_vmformer.pth",
        "--out", "$D\tier_h_stock_vmformer_$cond.json") | Out-Null
    Step "$cond bgmv2" @("run_stock_models.py", "--model", "bgmv2", "--spectrum", $S, "--truth", "$D\tier_h_sd",
        "--repo", "$T\BackgroundMattingV2", "--ckpt", "$T\BackgroundMattingV2\pretrained\pytorch_mobilenetv2.pth",
        "--out", "$D\tier_h_stock_bgmv2_$cond.json") | Out-Null
    Step "$cond matanyone t50" @("run_stock_models.py", "--model", "matanyone", "--spectrum", $S, "--truth", "$D\tier_h_sd",
        "--repo", "$T\MatAnyone", "--ckpt", "$T\MatAnyone\pretrained_models\matanyone.pth",
        "--mask-thresh", "50", "--pred-suffix", "_t50", "--out", "$D\tier_h_stock_matanyone_t50_$cond.json") | Out-Null
    # Part II: GRU-TTT on stock MobileNetV3 (C2, b654ef81), with its controls
    Step "$cond GRU-TTT" @("run_arms.py", "--spectrum", $S, "--truth", "$D\tier_h_sd",
        "--ttt-checkpoint", "$D\ttt_run_inplace_corr\ttt_step16500.pth", "--graft-point", "decode4_inplace",
        "--inner-lr", "0.09", "--inner-loss", "corr", "--seed", "0", "--pred-tag", "q_corr",
        "--configs", "stock,arm2,arm6a_ascent,arm6b_shuffled,arm6c_stats,arm6e_random",
        "--out", "$D\tier_h_q_corr_$cond.json") | Out-Null
    # Part II: online SOC on fit-1, with ascent and random controls
    Step "$cond SOC fit-1" @("modnet_part2.py", "--mode", "ladder", "--modnet-repo", "$T\MODNet",
        "--base", "$D\modnet_ft0_dec\ft0_modnet.pth", "--spectrum", $S,
        "--arms", "stock,soc_online,ascent,random", "--lr", "3e-5", "--tag", "ft0dec",
        "--out", "$D\tier_h_modnet2_ft0dec_$cond.json") | Out-Null
}

"PLAN S3.3 finished $(Get-Date -Format s)" | Out-File $Summary -Append -Encoding utf8
Stop-Transcript | Out-Null
Write-Host "`nDone. Summary: $Summary"
