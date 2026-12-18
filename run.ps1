$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
& "C:\Users\reque\AppData\Local\Python\pythoncore-3.14-64\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8010
