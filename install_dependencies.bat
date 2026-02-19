@echo off
set "TMP=d:\Cow_Behavior_Tracking\tmp"
set "TEMP=d:\Cow_Behavior_Tracking\tmp"
if not exist "%TMP%" mkdir "%TMP%"

echo Using temporary directory: %TMP% for installation.
echo Installing kagglehub and pandas...

venv\Scripts\python -m pip install kagglehub pandas --cache-dir "%TMP%" --no-warn-script-location

echo.
echo Installation complete.
pause
