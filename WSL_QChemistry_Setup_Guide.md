# Setting Up a Quantum Chemistry Environment on WSL with VS Code

## 1. Install WSL

In Windows PowerShell (run as Administrator):

```powershell
wsl --install
```

Restart your PC. On reboot, Ubuntu will finish installing and prompt you to create a username and password.

## 2. Create Virtual Environment

Open the Ubuntu terminal (from Start menu or Windows Terminal) and run:

```bash
sudo apt update && sudo apt install -y python3 python3-pip python3-venv build-essential cmake libhdf5-dev libopenblas-dev git
python3 -m venv ~/QChemistry
```

## 3. Activate the Environment

```bash
source ~/QChemistry/bin/activate
```

You should see `(QChemistry)` at the start of your prompt.

## 4. Install Packages

```bash
pip install numpy scipy matplotlib pyscf openfermion openfermionpyscf qiskit-aer
pip install git+https://github.com/UW-ERSL/PyEncode.git
```

## 5. Copy Project Files into WSL

```bash
cp -r /mnt/d/Dropbox/Personal/suresh/Software/Github/ERSL-Private/QuantumResearch/QuantumChemistry ~/QuantumChemistry-project
```

> **Note:** Working from the WSL home directory (`~/`) is faster and avoids interpreter-selection issues compared to working directly on `/mnt/d/...`.

## 6. Open VS Code

Launch VS Code from Windows normally.

## 7. Connect to WSL

Press `Ctrl+Shift+P` → **WSL: Connect to WSL**

Verify the bottom-left corner shows **WSL: Ubuntu**.

## 8. Install the Python Extension in WSL

Go to Extensions (`Ctrl+Shift+X`), search for **Python** (by Microsoft), and click **Install in WSL: Ubuntu**.

## 9. Open the Project Folder

Press `Ctrl+Shift+P` → **WSL: Open Folder in WSL...** → navigate to:

```
/home/ksuresh/QuantumChemistry-project
```

## 10. Select the Python Interpreter

Click the Python version shown in the bottom-right status bar, then choose **Enter interpreter path...** → **Find...** and browse to:

```
/home/ksuresh/QChemistry/bin/python3
```

i.e., navigate: `home` → `ksuresh` → `QChemistry` → `bin` → select `python3`.

## 11. Run Your Code

Either click the **▶ Run** button in the top-right corner, or activate the environment in the integrated terminal and run directly:

```bash
source ~/QChemistry/bin/activate
python molecular_lcu_decomposition.py
```

---

## Quick Reference

| Task | Command |
|------|---------|
| Activate environment | `source ~/QChemistry/bin/activate` |
| Install a new package | `pip install <package>` |
| Install from GitHub | `pip install git+https://github.com/user/repo.git` |
| List installed packages | `pip list` |
| Deactivate environment | `deactivate` |
| Remove environment | `rm -rf ~/QChemistry` |
