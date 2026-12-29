# SPDX-License-Identifier: MIT
# Read-only inspection is the default. A restart requires explicit operator intent.
[CmdletBinding(SupportsShouldProcess = $true, ConfirmImpact = 'High')]
param(
    [switch]$Restart,
    [switch]$WorkloadsStopped,
    [ValidateRange(5, 300)][int]$VerifyTimeoutSeconds = 30
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT) {
    throw 'This example is only for Windows.'
}
Import-Module (Join-Path $PSScriptRoot 'MxaManagerRecovery.psm1') -ErrorAction Stop
$serviceName = Get-MxaServiceName

function Get-MxaSnapshot {
    # The fixed service name is deliberately not a user-supplied selector.
    $services = @(Get-CimInstance -ClassName Win32_Service -Filter "Name = 'MxaManagerSvc'" -ErrorAction Stop)
    if ($services.Count -ne 1) { throw 'Expected exactly one MxaManagerSvc service.' }
    $service = $services[0]
    if ($service.Name -ne $serviceName) { throw 'Unexpected service identity.' }
    $controller = Get-Service -Name $serviceName -ErrorAction Stop
    $dependentCount = @($controller.DependentServices | Where-Object { $_.Status -ne 'Stopped' }).Count
    $managerProcessId = [int]$service.ProcessId
    $startUtc = $null
    $threadCount = $null
    $tcpCount = $null
    $tcpInspectionSucceeded = $false
    if ($managerProcessId -gt 0) {
        try {
            $process = Get-Process -Id $managerProcessId -ErrorAction Stop
            $startUtc = $process.StartTime.ToUniversalTime()
            # Thread count is optional diagnostic context, not a readiness test.
            try { $threadCount = $process.Threads.Count } catch { $threadCount = $null }
        } catch {
            $startUtc = $null
        }
        try {
            # Query all rows first so 'no matching results' for this PID is not
            # confused with a failed inspection. Report only a count, not addresses.
            $connections = @(Get-NetTCPConnection -ErrorAction Stop)
            $tcpCount = @($connections | Where-Object {
                $_.OwningProcess -eq $managerProcessId -and $_.State -eq 'Established'
            }).Count
            $tcpInspectionSucceeded = $true
        } catch {
            $tcpInspectionSucceeded = $false
        }
    }
    [pscustomobject]@{
        ServiceName = $service.Name
        ServiceType = $service.ServiceType
        State = [string]$service.State
        ProcessId = $managerProcessId
        ProcessStartUtc = $startUtc
        ThreadCount = $threadCount
        CanStop = [bool]$controller.CanStop
        RunningDependents = $dependentCount
        TcpInspectionSucceeded = $tcpInspectionSucceeded
        EstablishedTcpConnections = $tcpCount
        ObservedUtc = [datetime]::UtcNow
    }
}

$before = Get-MxaSnapshot
Assert-MxaServiceIdentity $before
if (-not $Restart) {
    $before
    return
}

$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = [Security.Principal.WindowsPrincipal]::new($identity)
$elevated = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
Assert-MxaRestartPreflight $before $elevated ([bool]$WorkloadsStopped)
$before
if (-not $PSCmdlet.ShouldProcess($serviceName, 'Restart only this service')) { return }

# Repeat the checks after the confirmation prompt. Abort if another operator
# already changed the process or a client connected in the meantime.
$recheck = Get-MxaSnapshot
Assert-MxaRestartPreflight $recheck $elevated ([bool]$WorkloadsStopped)
if ($recheck.ProcessId -ne $before.ProcessId -or $recheck.ProcessStartUtc -ne $before.ProcessStartUtc) {
    throw 'Manager process changed during preflight. Inspect again before restarting.'
}
$before = $recheck

# Vendor-documented SCM restart. No force, process termination, service
# configuration change, firmware/driver writes or host restart.
Restart-Service -Name $serviceName -ErrorAction Stop -Confirm:$false

$timer = [Diagnostics.Stopwatch]::StartNew()
do {
    $after = Get-MxaSnapshot
    if (Test-MxaRestartVerified $before $after) {
        [pscustomobject]@{
            ManagerServiceRestartVerified = $true
            Before = $before
            After = $after
            HardwareInferenceVerified = $false
        }
        return
    }
    Start-Sleep -Milliseconds 500
} while ($timer.Elapsed.TotalSeconds -lt $VerifyTimeoutSeconds)
$after
throw 'Restart was requested, but a new Running manager process was not verified. Inspect SCM status; no further restart attempted.'
