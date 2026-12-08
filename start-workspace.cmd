@echo off
setlocal
cd /d "%~dp0"
if not exist repoguard_v2\.venv\Scripts\python.exe (
  echo Follow the fresh-checkout setup in repoguard_v2\docs\WORKSPACE.md first.
  pause
  exit /b 1
)
if not exist frontend\dist\index.html (
  pushd frontend
  call npm run build
  if errorlevel 1 exit /b 1
  popd
)
echo Open http://127.0.0.1:8000/app/ in your browser. Press Ctrl+C here to stop.
if "%RG_GENERATOR%"=="" set RG_GENERATOR=ollama
repoguard_v2\.venv\Scripts\python.exe -m uvicorn repoguard_v2.web:app --host 127.0.0.1 --port 8000
if errorlevel 1 pause
