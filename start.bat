@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -m venv .venv
if errorlevel 1 goto fail
echo Installing libraries. The first time can take a few minutes.
.venv\Scripts\python.exe -m pip install -q -r requirements-dev.txt
if errorlevel 1 goto fail
if "%GEMINI_API_KEY%"=="" set /p GEMINI_API_KEY=Paste your Gemini API key and press Enter: 
if "%1"=="test" goto test
if "%1"=="samples" goto samples
echo.
echo When you see "Application startup complete", open http://localhost:8000
echo Press Ctrl+C to stop.
.venv\Scripts\python.exe -m uvicorn bench.dev:app --reload --reload-dir app --reload-dir bench
goto end
:test
.venv\Scripts\python.exe -m bench.run --live
goto end
:samples
.venv\Scripts\python.exe -m bench.samples %2
goto end
:fail
echo.
echo Setup failed. Copy the error above and send it to get help. Do not include your key.
:end
pause
