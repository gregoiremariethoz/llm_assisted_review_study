param([switch]$OpenBrowser)
$ErrorActionPreference = 'Stop'
$projectPath = $PSScriptRoot
$pythonExe = Join-Path $projectPath '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) { throw 'Set up .venv and install the project first; see README.md.' }
$logDirectory = Join-Path $projectPath '.papercheck\launcher'
New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null
$recordPath = Join-Path $logDirectory 'processes.json'
$owned = @()
if (Test-Path -LiteralPath $recordPath) { $owned = @(Get-Content -LiteralPath $recordPath -Raw | ConvertFrom-Json) }
function Test-Endpoint([string]$Address) {
    try { return (Invoke-WebRequest -Uri $Address -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200 }
    catch { return $false }
}
if (-not (Test-Endpoint 'http://127.0.0.1:8001/api/health')) {
    $apiProcess = Start-Process -FilePath $pythonExe -ArgumentList @('-m','papercheck.cli','serve') -WorkingDirectory $projectPath -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $logDirectory 'api.out.log') -RedirectStandardError (Join-Path $logDirectory 'api.err.log')
    $owned += [PSCustomObject]@{id=$apiProcess.Id; started=$apiProcess.StartTime.ToUniversalTime().ToString('o'); role='api'}
    for ($attempt=0; $attempt -lt 30; $attempt++) {
        if (Test-Endpoint 'http://127.0.0.1:8001/api/health') { break }
        if ($apiProcess.HasExited) { throw 'The backend exited. Inspect .papercheck/launcher/api.err.log.' }
        Start-Sleep -Milliseconds 500
    }
}
if (-not (Test-Endpoint 'http://127.0.0.1:8501/_stcore/health')) {
    $uiPath = Join-Path $projectPath 'papercheck\ui.py'
    $uiArguments = @('-m','streamlit','run',('"' + $uiPath + '"'),'--server.address','127.0.0.1','--server.port','8501','--server.headless','true','--browser.gatherUsageStats','false')
    $uiProcess = Start-Process -FilePath $pythonExe -ArgumentList $uiArguments -WorkingDirectory $projectPath -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $logDirectory 'ui.out.log') -RedirectStandardError (Join-Path $logDirectory 'ui.err.log')
    $owned += [PSCustomObject]@{id=$uiProcess.Id; started=$uiProcess.StartTime.ToUniversalTime().ToString('o'); role='ui'}
}
ConvertTo-Json -InputObject @($owned) | Set-Content -LiteralPath $recordPath -Encoding UTF8
Write-Output 'PaperCheck: http://127.0.0.1:8501'
Write-Output 'API docs:   http://127.0.0.1:8001/docs'
$owned | Format-Table role,id
if ($OpenBrowser) { Start-Process 'http://127.0.0.1:8501' }
