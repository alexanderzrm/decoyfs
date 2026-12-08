# Installs the DecoyFS graphical interface for the current user (no administrator rights).
#   -Source   pip requirement or local folder with pyproject.toml. Default: the repository two levels up if
#             present, otherwise the PyPI package "decoyfs".
#   -Dir      install folder (default %LOCALAPPDATA%\DecoyFS)
param(
    [string]$Source = "",
    [string]$Dir = (Join-Path $env:LOCALAPPDATA "DecoyFS")
)
$ErrorActionPreference = "Stop"

function Find-Python {
    foreach ($cmd in @("py -3", "python", "python3")) {
        $parts = $cmd.Split(" ")
        $exe = Get-Command $parts[0] -ErrorAction SilentlyContinue
        if (-not $exe) { continue }
        try {
            $args2 = @() + $parts[1..($parts.Length)] | Where-Object { $_ }
            $v = & $exe.Source @args2 -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
            if ($v -and [version]$v -ge [version]"3.10") { return @{ Exe = $exe.Source; Args = $args2 } }
        } catch { }
    }
    return $null
}

Write-Host "DecoyFS installer"
$py = Find-Python
if (-not $py) {
    Write-Host "Python 3.10 or newer was not found. Installing Python 3.12 for this user..."
    winget install -e --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements
    $cand = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
    if (-not (Test-Path $cand)) { throw "Python could not be installed automatically. Install it from https://www.python.org/downloads/ and run this file again." }
    $py = @{ Exe = $cand; Args = @() }
}
$pyExe = $py.Exe; $pyArgs = @($py.Args)

if (-not $Source) {
    $repo = Resolve-Path (Join-Path $PSScriptRoot "..\..") -ErrorAction SilentlyContinue
    if ($repo -and (Test-Path (Join-Path $repo "pyproject.toml"))) { $Source = $repo.Path } else { $Source = "decoyfs" }
}
Write-Host "Installing from: $Source"

New-Item -ItemType Directory -Force $Dir | Out-Null
$venv = Join-Path $Dir "venv"
if (-not (Test-Path (Join-Path $venv "Scripts\python.exe"))) {
    & $pyExe @pyArgs -m venv $venv
}
$vpy = Join-Path $venv "Scripts\python.exe"
& $vpy -m pip install --upgrade pip --quiet
$spec = "$Source[gui]"
& $vpy -m pip install --upgrade $spec
if ($LASTEXITCODE -ne 0) { throw "pip could not install DecoyFS. Check the internet connection and try again." }

$launcher = Join-Path $Dir "DecoyFS.bat"
Set-Content -Path $launcher -Encoding ASCII -Value @(
    "@echo off",
    "title DecoyFS",
    "echo Starting DecoyFS. Keep this window open while you use it; close it to stop.",
    "`"$vpy`" -m decoyfs.app.cli"
)

# Icon shipped inside the installed package; keep a copy next to the launcher so the shortcut survives upgrades.
$icoSrc = & $vpy -c "import os, decoyfs.app as a; print(os.path.join(os.path.dirname(a.__file__), 'assets', 'decoyfs.ico'))"
$icon = Join-Path $Dir "decoyfs.ico"
if ($icoSrc -and (Test-Path $icoSrc)) { Copy-Item $icoSrc $icon -Force }

$desktop = [Environment]::GetFolderPath("Desktop")
$lnk = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $desktop "DecoyFS.lnk"))
$lnk.TargetPath = $launcher
$lnk.WorkingDirectory = [Environment]::GetFolderPath("MyDocuments")
$lnk.Description = "DecoyFS feature selection"
if (Test-Path $icon) { $lnk.IconLocation = "$icon,0" }
$lnk.Save()

Write-Host ""
Write-Host "Done. Use the DecoyFS shortcut on the desktop. Your data stays on this computer."
