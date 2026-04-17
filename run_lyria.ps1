param(
  [string]$Prompt = "Create a simple, uplifting corporate background track with acoustic guitar. Instrumental only.",
  [string]$Out = "generated_music/lyria_loop.mp3",
  [string]$Model = "lyria-3-clip-preview"
)

if (-not $env:GOOGLE_API_KEY) {
  Write-Host "GOOGLE_API_KEY is not set in this terminal session." -ForegroundColor Yellow
  Write-Host "Set it for this session with:" -ForegroundColor Yellow
  Write-Host '  $env:GOOGLE_API_KEY = "YOUR_NEW_KEY"' -ForegroundColor Cyan
  exit 1
}

& c:/Users/yoyo7/librono_app/.venv/Scripts/python.exe c:/Users/yoyo7/librono_app/lyria_generate.py --prompt $Prompt --out $Out --model $Model
exit $LASTEXITCODE
