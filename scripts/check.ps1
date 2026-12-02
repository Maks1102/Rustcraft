#!/usr/bin/env powershell
# Full local verification: fmt + clippy + tests.
#
# On Windows with the `x86_64-pc-windows-gnu` Rust toolchain, `dlltool` needs a GNU
# assembler (`as.exe`). If MSYS2 is installed we add its mingw64 binutils to PATH.
# (On the `x86_64-pc-windows-msvc` toolchain with Visual Studio Build Tools, none of
# this is needed.)
#
# We use the active toolchain; pick yours with `rustup default ...`.

$ErrorActionPreference = "Stop"

# GNU toolchain: make `as.exe` discoverable for dlltool.
$msysBin = "C:\msys64\mingw64\bin"
if ((Test-Path "$msysBin\as.exe") -and ($env:PATH -notlike "*$msysBin*")) {
    $env:PATH = "$msysBin;$env:PATH"
}

function Invoke-Step {
    param([string]$Name, [scriptblock]$Body)
    Write-Host "== $Name ==" -ForegroundColor Cyan
    & $Body
    # PowerShell 5.1 does not stop on native-command failure; check explicitly.
    if ($LASTEXITCODE -ne 0) {
        throw "$Name failed (exit code $LASTEXITCODE)"
    }
}

Invoke-Step "cargo fmt --check" { cargo fmt --check }
Invoke-Step "cargo clippy"      { cargo clippy --all-targets -- -D warnings }
Invoke-Step "cargo test"        { cargo test }

Write-Host "All checks passed." -ForegroundColor Green
