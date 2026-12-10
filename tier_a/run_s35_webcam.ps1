# PLAN S3.3b (tasks.md 2026-12-10): the author's webcam clips, qualitative only.
# Run IN THE SAME PowerShell session where Mat-ltt is active and ffmpeg/ffprobe are on PATH:
#     conda activate Mat-ltt
#     cd D:\Bach_Khoa\Thac_si\RVM-TTT\tier_a
#     Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
#     .\run_s35_webcam.ps1
# There is no ground truth: the scores the runners print (against zero placeholders) are meaningless.
# Log: $D\s35_run_log.txt; per-step summary: $D\s35_summary.txt. GPU clocks: UNLOCKED.

$D = "D:\Bach_Khoa\Thac_si\Dataset"
$T = "D:\Bach_Khoa\Thac_si"
$S = "$D\webcam_spectrum"
$Summary = Join-Path $D "s35_summary.txt"

& python -c "import numpy, cv2, torch; assert torch.cuda.is_available(), 'no CUDA'"
if ($LASTEXITCODE -ne 0) { Write-Host "STOP: not the Mat-ltt python, or no CUDA."; exit 1 }
if (-not (Get-Command ffprobe -ErrorAction SilentlyContinue)) { Write-Host "STOP: ffprobe is not on PATH."; exit 1 }
Start-Transcript -Path (Join-Path $D "s35_run_log.txt") -Append | Out-Null
"PLAN S3.3b started $(Get-Date -Format s)" | Out-File $Summary -Encoding utf8

function Step($name, [string[]]$cmd) {
    $t0 = Get-Date
    Write-Host "`n===== $name  ($($t0.ToString('s'))) =====`n$($cmd -join ' ')"
    & python @cmd | Out-Host
    $code = $LASTEXITCODE
    $min = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    $line = "{0,-28} exit {1}  {2,6} min  ended {3}" -f $name, $code, $min, (Get-Date -Format s)
    Write-Host $line
    $line | Out-File $Summary -Append -Encoding utf8
    return $code
}

$c = Step "prepare" @("webcam_prepare.py", "--root", $D)
if ($c -ne 0) { "STOP: prepare failed" | Out-File $Summary -Append -Encoding utf8; Stop-Transcript | Out-Null; exit 1 }
Step "rvm" @("run_stock_models.py", "--model", "rvm", "--spectrum", $S, "--out", "$D\webcam_stock_rvm.json") | Out-Null
Step "vmformer" @("run_stock_models.py", "--model", "vmformer", "--spectrum", $S, "--repo", "$T\VMFormer",
    "--ckpt", "$T\VMFormer\pretrained\512x288_mv3_vmformer.pth", "--out", "$D\webcam_stock_vmformer.json") | Out-Null
Step "bgmv2" @("run_stock_models.py", "--model", "bgmv2", "--spectrum", $S, "--repo", "$T\BackgroundMattingV2",
    "--ckpt", "$T\BackgroundMattingV2\pretrained\pytorch_mobilenetv2.pth", "--out", "$D\webcam_stock_bgmv2.json") | Out-Null
Step "GRU-TTT" @("run_arms.py", "--spectrum", $S, "--ttt-checkpoint", "$D\ttt_run_inplace_corr\ttt_step16500.pth",
    "--graft-point", "decode4_inplace", "--inner-lr", "0.09", "--inner-loss", "corr", "--seed", "0",
    "--pred-tag", "q_corr", "--configs", "stock,arm2", "--out", "$D\webcam_q_corr.json") | Out-Null
# modnet_part2 writes into existing prediction folders without clearing them: remove stale frames first
Remove-Item -Recurse -Force "${S}_pred_modnet2_ft0dec_stock", "${S}_pred_modnet2_ft0dec_soc_online" -ErrorAction SilentlyContinue
Step "SOC fit-1" @("modnet_part2.py", "--mode", "ladder", "--modnet-repo", "$T\MODNet",
    "--base", "$D\modnet_ft0_dec\ft0_modnet.pth", "--spectrum", $S, "--arms", "stock,soc_online",
    "--lr", "3e-5", "--tag", "ft0dec", "--out", "$D\webcam_modnet2_ft0dec.json") | Out-Null

"PLAN S3.3b finished $(Get-Date -Format s)" | Out-File $Summary -Append -Encoding utf8
Stop-Transcript | Out-Null
Write-Host "`nDone. Summary: $Summary"
