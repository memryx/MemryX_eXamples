# MemryX Examples Launcher

The **MemryX Examples Launcher** is a browser-based interface for exploring and running applications from the MemryX examples repository.

<picture>
  <img src="assets/gui_gif.gif" alt="MemryX Examples Launcher preview">
</picture>

It brings the most common example workflows into one place, so you can:

- Browse examples by category
- Open example documentation and tutorials quickly
- Launch supported demos from the browser
- Monitor live runtime logs

## Getting Started

Choose the installation flow that matches your setup.

### Option 1: Install from GitHub

Use this option to install the launcher directly from the repository.

```bash
python3 -m venv mxgui
source mxgui/bin/activate
pip install --upgrade pip
pip install --extra-index-url https://developer.memryx.com/pip -e "memryx-examples-launcher[memryx-sdk] @ git+https://github.com/memryx/MemryX_eXamples.git@release"
example_launcher
```

### Option 2: Install from a local checkout

Use this option if you already have the repository cloned locally.

```bash
python3 -m venv mxgui
source mxgui/bin/activate
pip install --upgrade pip
pip install --extra-index-url https://developer.memryx.com/pip -e ".[memryx-sdk]"
example_launcher
```



> [!NOTE]
> The launcher starts a local web server and automatically opens the application in your default browser at `http://localhost:8080`.

## Typical Workflow

1. Activate the virtual environment:

   ```bash
   source .venv/bin/activate
   ```

2. Start the launcher:

   ```bash
   example_launcher
   ```

3. In the browser, select an example and click **Run**
4. Monitor the output in the live panel
5. Stop the launcher with `Ctrl+C`

## What the Launcher Provides

The launcher helps you:

- Explore available examples from a single dashboard
- Navigate examples by category
- Access example documentation and tutorials quickly
- Launch supported applications without manually entering each directory
- Watch runtime logs as the example executes

## Troubleshooting

### Example fails after clicking Run

The launcher can start an example, but each example may still require its own:

- model files
- assets
- dependencies
- environment setup

If an example fails to run, open that example’s README and verify that all prerequisites have been completed.

### Example opens, but MXA inference is unavailable on Windows

A running browser launcher or demo process does not establish that the MXA hardware path is working. For an already-installed Windows runtime, first check the version-appropriate [MemryX runtime documentation](https://developer.memryx.com/get_started/install_windows.html) and verify the `MxaManagerSvc` service and device detection. Do not restart the manager while any local or remote SDK workload is active. The [Windows MXA Manager recovery example](../runtime_utilities/windows_manager_recovery/README.md) provides a read-only inspection and an optional, explicit manager-only restart with operator confirmation. After a restart, check actual device detection and then rerun a known-good example; a new service PID alone does not establish working inference. See [discussion #18](https://github.com/memryx/MemryX_eXamples/discussions/18).

### Browser does not open automatically

If the launcher does not open a browser window automatically, open the following URL manually:

```text
http://localhost:8080
```

## License

This application is part of the MemryX examples repository and is distributed under the [LGPL](LICENSE.md).

### Third-Party Components

This launcher may depend on third-party Python packages and other open-source components. Please refer to those projects for their respective license terms.
