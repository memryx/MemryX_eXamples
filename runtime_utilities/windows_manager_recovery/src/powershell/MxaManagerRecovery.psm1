# SPDX-License-Identifier: MIT
Set-StrictMode -Version Latest

function Get-MxaServiceName {
    'MxaManagerSvc'
}

function Assert-MxaServiceIdentity {
    param([Parameter(Mandatory)]$Snapshot)

    if ($Snapshot.ServiceName -ne (Get-MxaServiceName)) {
        throw 'Unexpected service identity; refusing manager recovery.'
    }
    if ($Snapshot.ServiceType -ne 'Own Process') {
        throw 'The manager is not a dedicated service process; refusing recovery.'
    }
}

# A pure preflight over observed state, not a hardware availability claim.
function Assert-MxaRestartPreflight {
    param(
        [Parameter(Mandatory)]$Snapshot,
        [Parameter(Mandatory)][bool]$Elevated,
        [Parameter(Mandatory)][bool]$WorkloadsStopped
    )

    Assert-MxaServiceIdentity $Snapshot
    if (-not $Elevated) { throw 'Run PowerShell as administrator for a restart.' }
    if (-not $WorkloadsStopped) {
        throw 'Stop all local and remote MXA workloads and explicitly confirm -WorkloadsStopped.'
    }
    if ($Snapshot.State -ne 'Running' -or $Snapshot.ProcessId -le 0 -or
        $null -eq $Snapshot.ProcessStartUtc) {
        throw 'Manager is not running with a verifiable process. Inspect service state first.'
    }
    if (-not $Snapshot.CanStop -or $Snapshot.RunningDependents -ne 0) {
        throw 'Manager cannot be stopped safely or another service depends on it.'
    }
    if (-not $Snapshot.TcpInspectionSucceeded -or
        $null -eq $Snapshot.EstablishedTcpConnections) {
        throw 'Established TCP sessions could not be inspected; do not restart.'
    }
    if ($Snapshot.EstablishedTcpConnections -ne 0) {
        throw 'Established TCP sessions still exist. Close MXA clients and recheck.'
    }
}

function Test-MxaRestartVerified {
    param([Parameter(Mandatory)]$Before, [Parameter(Mandatory)]$After)

    Assert-MxaServiceIdentity $Before
    Assert-MxaServiceIdentity $After
    return (
        $Before.State -eq 'Running' -and $Before.ProcessId -gt 0 -and
        $null -ne $Before.ProcessStartUtc -and
        $After.State -eq 'Running' -and $After.ProcessId -gt 0 -and
        $After.ProcessId -ne $Before.ProcessId -and
        $null -ne $After.ProcessStartUtc -and
        $After.ProcessStartUtc -gt $Before.ProcessStartUtc
    )
}

Export-ModuleMember -Function Get-MxaServiceName, Assert-MxaServiceIdentity, Assert-MxaRestartPreflight, Test-MxaRestartVerified
