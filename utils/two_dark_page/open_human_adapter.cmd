@echo off
setlocal
set "ROOT=%~dp0..\.."
pushd "%ROOT%" || exit /b 1
set "PYTHONPATH=%ROOT%\build-python-native;%ROOT%\src;%PYTHONPATH%"
if not defined JUNQI_PYTHON set "JUNQI_PYTHON=python"
"%JUNQI_PYTHON%" -m utils.two_dark_page.human_adapter --port 8766 %*
set "STATUS=%ERRORLEVEL%"
popd
exit /b %STATUS%
