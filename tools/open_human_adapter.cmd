@echo off
setlocal
set "ROOT=%~dp0.."
set "PYTHONPATH=%ROOT%\build-python-native;%ROOT%\src;%PYTHONPATH%"
if not defined JUNQI_PYTHON set "JUNQI_PYTHON=python"
"%JUNQI_PYTHON%" "%ROOT%\tools\human_adapter.py" --port 8766 %*
endlocal
