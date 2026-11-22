$ErrorActionPreference = 'Stop'
$recordPath = Join-Path $PSScriptRoot '.papercheck\launcher\processes.json'
if (-not (Test-Path -LiteralPath $recordPath)) { Write-Output 'No launcher-owned processes are recorded.'; return }
$expectedPython = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '.venv\Scripts\python.exe'))
foreach ($entry in @(Get-Content -LiteralPath $recordPath -Raw | ConvertFrom-Json)) {
    $process = Get-Process -Id $entry.id -ErrorAction SilentlyContinue
    if ($process -and $process.Path -eq $expectedPython -and $process.StartTime.ToUniversalTime().ToString('o') -eq $entry.started) {
        Stop-Process -Id $process.Id
        Write-Output ('Stopped PaperCheck ' + $entry.role + ' (' + $entry.id + ')')
    }
}
Remove-Item -LiteralPath $recordPath
