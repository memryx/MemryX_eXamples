# Windows MXA Manager service recovery

For an installed Windows MemryX runtime, this small maintenance example wraps the vendor-documented `MxaManagerSvc` restart with preflight and process-replacement checks. It is intended for a maintenance window, not an automatic watchdog. It does not execute an inference model.

## Overview

| Property | Details |
|---|---|
| Platform | Windows 10/11 with an already-installed MemryX Windows runtime |
| Target | Only the Windows service named `MxaManagerSvc` |
| Input | Current SCM service and process state, TCP session count, explicit workload-stop confirmation |
| Output | Before/after service state, PID, process start time, optional thread count; an explicit manager-restart result |
| DFP/model | None; no model assets are required |
| License | [MIT](LICENSE.md) |

## Requirements

- Windows PowerShell 5.1 or PowerShell 7 on Windows; built-in CIM, process, service and NetTCPIP cmdlets. No additional packages or downloads.
- A working, installed Windows SDK/driver pair. See [current Windows SDK support](https://developer.memryx.com/get_started/install_windows.html) and the [Windows SDK 2.1 installation guide](https://developer.memryx.com/2p1/get_started/install_windows.html). This example does not install or update the SDK, driver, or firmware.
- To restart, open PowerShell with **Run as administrator**. This example does not elevate itself.

## Running the example

### 1. Inspect only

From this example directory, run:

```powershell
.\src\powershell\Restart-MxaManager.ps1
```

This reads the exact service and its process. No restart is performed by default. Thread count, if available, is diagnostic information only.

### 2. Quiesce the workloads

Stop accepting new inference work. Wait for existing calls to finish, release SDK accelerator objects/DFPs, and close clients on this host and any remote clients using this manager. Stop benchmark and example applications gracefully. In particular, [Shared and Local modes](https://developer.memryx.com/2p1/runtime/usage/shared_local.html) can have different ownership paths: a quiet TCP snapshot does **not** establish that Local-mode, direct-driver, remote, queued, or future work is absent. If you cannot establish quiescence, do not restart.

The helper additionally checks that the service is a dedicated, running, stoppable process with no running dependent services and no observed established TCP connections. A failed TCP inspection is a refusal, not a zero-session result. An idle operator confirmation is mandatory; there is no documented universal idle detector used here. Keep clients quiesced through verification.

### 3. Preview and explicitly restart

In an elevated PowerShell window, after step 2:

```powershell
.\src\powershell\Restart-MxaManager.ps1 -Restart -WorkloadsStopped -WhatIf
.\src\powershell\Restart-MxaManager.ps1 -Restart -WorkloadsStopped
```

The second command asks for confirmation and repeats the preflight before the single service restart. It uses Windows Service Control Manager, without forcing dependents to stop. The result is accepted only when the service reports `Running`, with a different nonzero PID and a newer process start time. The default 30-second verification window begins **after** `Restart-Service` returns; this is not a timeout for the SCM restart operation itself.

An inspection failure, refused restart, or unverified result is an error, never a successful recovery. Investigate the service state and SDK logs rather than repeatedly restarting or terminating processes. This example neither reboots the machine nor changes driver, firmware, network configuration, service startup settings, or models.

### 4. Verify the actual accelerator separately

After a verified manager restart, while other workloads remain quiesced, the SDK guide recommends checking device detection:

```powershell
acclBench --hello
```

A device listing is not a completed inference. Run an appropriate known-good, SDK-compatible example separately and confirm its actual outputs before returning workloads to service. If the example still fails, retain its error and SDK/driver/firmware compatibility information; a manager restart is not a substitute for diagnosing DFP or stream failures.

## Observed motivation and validation

In one Windows SDK 2.1 troubleshooting session, a manual service-only restart changed the manager PID and reduced its observed thread count from 4,133 to 11. The accelerator returned to a ready device state; a legacy native inference path still timed out. In the same session, the official SDK benchmark in shared mode connected to all four chips but did not complete by the bounded 20-second deadline. Its displayed FPS was zero; an independent callback count was not obtained. The native registry separately recorded zero completed requests. These observations motivated distinguishing manager recovery from inference health. They do **not** establish a thread-leak diagnosis, universal threshold, or a fix for all workloads. This new helper was not the tool that performed that recovery.

This continues the original public [Windows manager-boundary troubleshooting request, discussion #18](https://github.com/memryx/MemryX_eXamples/discussions/18) and its [public companion notes](https://github.com/grtninja/mx3-public-shim/blob/eeed56e2447adc5a26d306bb6d21619bb6d962f2/contrib/memryx/MemryX_eXamples_COMPANION_PR_CANDIDATE.md). The notes are background evidence only; the example does not import or require the shim.

Source-only tests use synthetic service-state records and parse the entrypoint without invoking the Windows service or any accelerator:

```powershell
.\tests\Test-MxaManagerRecovery.ps1
```

The helper's complete elevated live-restart path still needs a controlled maintenance-window test. Its pure preflight tests are not hardware validation.

## References and third-party licenses

- [MemryX SDK 2.1 Windows guide](https://developer.memryx.com/2p1/get_started/install_windows.html): service restart and `acclBench --hello` procedure.
- [MXA Manager and Shared/Local mode](https://developer.memryx.com/2p1/runtime/usage/shared_local.html): manager access and ownership model.
- [Microsoft Restart-Service](https://learn.microsoft.com/powershell/module/microsoft.powershell.management/restart-service): SCM restart and permissions.
- [Microsoft Win32_Service](https://learn.microsoft.com/windows/win32/cimwin32prov/win32-service): service process identity and state.
- [Microsoft Get-NetTCPConnection](https://learn.microsoft.com/powershell/module/nettcpip/get-nettcpconnection): established TCP connection inspection.

This example is original MIT-licensed PowerShell source. No third-party code, SDK binaries, models, or other third-party assets are redistributed.
