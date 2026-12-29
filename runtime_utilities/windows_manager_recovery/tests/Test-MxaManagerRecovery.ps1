# SPDX-License-Identifier: MIT
# Source-only checks: no service queries, process launches, or hardware I/O.
$ErrorActionPreference = 'Stop'
$source = Join-Path $PSScriptRoot '..\src\powershell'
Import-Module (Join-Path $source 'MxaManagerRecovery.psm1') -Force
$script:passed = 0

function Assert-True([bool]$Condition, [string]$Description) {
    if (-not $Condition) { throw "FAIL: $Description" }
    $script:passed++
}
function Assert-Throws([scriptblock]$Action, [string]$Text) {
    try { & $Action } catch {
        Assert-True ($_.Exception.Message -like "*$Text*") "expected refusal: $Text"
        return
    }
    throw "FAIL: expected refusal: $Text"
}
function New-Snapshot {
    param([hashtable]$Overrides = @{})
    $values = @{
        ServiceName = 'MxaManagerSvc'; ServiceType = 'Own Process'; State = 'Running'
        ProcessId = 100; ProcessStartUtc = [datetime]'2026-01-01T00:00:00Z'
        CanStop = $true; RunningDependents = 0; TcpInspectionSucceeded = $true
        EstablishedTcpConnections = 0; ThreadCount = 11
    }
    foreach ($key in $Overrides.Keys) { $values[$key] = $Overrides[$key] }
    [pscustomobject]$values
}

$before = New-Snapshot
Assert-MxaRestartPreflight $before $true $true
Assert-True $true 'valid preflight'
Assert-Throws { Assert-MxaRestartPreflight $before $false $true } 'administrator'
Assert-Throws { Assert-MxaRestartPreflight $before $true $false } 'workloads'
Assert-Throws { Assert-MxaRestartPreflight (New-Snapshot @{ServiceName='OtherSvc'}) $true $true } 'identity'
Assert-Throws { Assert-MxaRestartPreflight (New-Snapshot @{ServiceType='Share Process'}) $true $true } 'dedicated'
Assert-Throws { Assert-MxaRestartPreflight (New-Snapshot @{State='Stop Pending'}) $true $true } 'not running'
Assert-Throws { Assert-MxaRestartPreflight (New-Snapshot @{ProcessId=0}) $true $true } 'not running'
Assert-Throws { Assert-MxaRestartPreflight (New-Snapshot @{ProcessStartUtc=$null}) $true $true } 'not running'
Assert-Throws { Assert-MxaRestartPreflight (New-Snapshot @{CanStop=$false}) $true $true } 'cannot be stopped safely'
Assert-Throws { Assert-MxaRestartPreflight (New-Snapshot @{RunningDependents=1}) $true $true } 'cannot be stopped safely'
Assert-Throws { Assert-MxaRestartPreflight (New-Snapshot @{TcpInspectionSucceeded=$false}) $true $true } 'could not be inspected'
Assert-Throws { Assert-MxaRestartPreflight (New-Snapshot @{EstablishedTcpConnections=$null}) $true $true } 'could not be inspected'
Assert-Throws { Assert-MxaRestartPreflight (New-Snapshot @{EstablishedTcpConnections=1}) $true $true } 'still exist'
$after = New-Snapshot @{ProcessId=101; ProcessStartUtc=[datetime]'2026-01-01T00:01:00Z'}
Assert-True (Test-MxaRestartVerified $before $after) 'new manager process verified'
Assert-True (-not (Test-MxaRestartVerified $before (New-Snapshot @{ProcessId=100; ProcessStartUtc=$after.ProcessStartUtc}))) 'same PID refused'
Assert-True (-not (Test-MxaRestartVerified $before (New-Snapshot @{State='Start Pending'; ProcessId=101; ProcessStartUtc=$after.ProcessStartUtc}))) 'pending state refused'
Assert-True (-not (Test-MxaRestartVerified $before (New-Snapshot @{ProcessId=101; ProcessStartUtc=$null}))) 'unknown process start refused'
Assert-True (-not (Test-MxaRestartVerified $before (New-Snapshot @{ProcessId=101; ProcessStartUtc=$before.ProcessStartUtc}))) 'stale process start refused'
Assert-Throws { Test-MxaRestartVerified $before (New-Snapshot @{ServiceName='OtherSvc'}) } 'identity'

# Parse, never execute, the operational entrypoint and enforce its narrow target.
$tokens = $null; $errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile((Join-Path $source 'Restart-MxaManager.ps1'), [ref]$tokens, [ref]$errors)
Assert-True ($errors.Count -eq 0) 'entrypoint syntax'
$commands = $ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.CommandAst] }, $true)
$restartCommands = @($commands | Where-Object { $_.GetCommandName() -eq 'Restart-Service' })
Assert-True ($restartCommands.Count -eq 1) 'one SCM restart operation'
Assert-True ($restartCommands[0].Extent.Text -match 'Restart-Service\s+-Name\s+\$serviceName\b') 'restart fixed selector'
Assert-True ($restartCommands[0].Extent.Text -notmatch '\s-Force\b') 'no forced restart'
$forbidden = @($commands | Where-Object {
    $_.GetCommandName() -in @('Stop-Process', 'taskkill', 'Restart-Computer', 'Stop-Computer', 'Set-Service', 'sc.exe', 'pnputil', 'Start-Process')
})
Assert-True ($forbidden.Count -eq 0) 'no process kill, reboot, service configuration or installer commands'
Write-Output "$script:passed source-only checks passed. No live service or accelerator was accessed."
