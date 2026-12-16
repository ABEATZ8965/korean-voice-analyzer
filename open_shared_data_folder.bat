@echo off
setlocal
call "%~dp0runtime_env.bat"
start "" explorer "%KVA_HOME%"
