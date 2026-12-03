@echo off
rem Double-click to start Afterglow on Windows.
cd /d "%~dp0.."
set "UV=launch\tools\windows\uv.exe"
if not exist "%UV%" set "UV=uv"
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
  mkdir "%USERPROFILE%\.streamlit" 2>nul
  (echo [general]& echo email = "")> "%USERPROFILE%\.streamlit\credentials.toml"
)
echo.
echo   Starting Afterglow.
echo   First time on this laptop: it downloads Python and its libraries (about 400 MB, a few minutes).
echo   After that it opens in seconds. Keep this window open while you use it; close it to stop.
echo.
"%UV%" run --no-project --python 3.12 --with-requirements requirements.txt streamlit run app/afterglow.py
pause
