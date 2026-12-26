<#
.SYNOPSIS
    One-command launcher for AnimeCut v2 (Script -> Local Motion-Comic MP4).

.EXAMPLE
    .\start.ps1
    .\start.ps1 -ProjectName my_story -Script tests\sample_script.txt -Template graphic_noir -Backend diffusers
#>
param(
    [string]$ProjectName = "",
    [string]$Script = "",
    [ValidateSet("anime", "graphic_noir", "risograph", "super_flat", "")]
    [string]$Template = "",
    [ValidateSet("single_style", "multi_style")]
    [string]$Mode = "single_style",
    [ValidateSet("diffusers", "procedural", "")]
    [string]$Backend = "",
    [string]$Music = "",
    [switch]$UseOllama
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Select GPU venv automatically if installed
$GpuPy = Join-Path $PSScriptRoot ".venv_gpu\Scripts\python.exe"
if (Test-Path $GpuPy) {
    $Py = $GpuPy
    $DefaultBackend = "diffusers"
} else {
    $Py = "python"
    $DefaultBackend = "procedural"
}

Write-Host ""
Write-Host "=== AnimeCut v2 Launcher ===" -ForegroundColor Cyan
Write-Host "Python : $Py"

if (-not $ProjectName) {
    $ProjectName = Read-Host "Project name [demo]"
    if (-not $ProjectName) { $ProjectName = "demo" }
}
if (-not $Script) {
    $Script = Read-Host "Script path [tests\sample_script.txt]"
    if (-not $Script) { $Script = "tests\sample_script.txt" }
}
if (-not $Template) {
    $Template = Read-Host "Template (anime / graphic_noir / risograph / super_flat) [anime]"
    if (-not $Template) { $Template = "anime" }
}
if (-not $Backend) {
    $Backend = Read-Host "Visual backend (diffusers / procedural) [$DefaultBackend]"
    if (-not $Backend) { $Backend = $DefaultBackend }
}

if (-not (Test-Path $Script)) {
    throw "Script file not found: $Script"
}

$ProjDb = Join-Path $PSScriptRoot "projects\$ProjectName\project.db"
if (-not (Test-Path $ProjDb)) {
    Write-Host "`n[1/2] Creating project '$ProjectName' ($Template, $Mode)..." -ForegroundColor Yellow
    $createArgs = @("cli.py", "create", $ProjectName, $Script, "--template", $Template, "--mode", $Mode)
    if ($Music) {
        $createArgs += @("--music", $Music)
    }
    & $Py @createArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "`n[1/2] Project '$ProjectName' already exists — resuming incomplete stages..." -ForegroundColor Yellow
}

Write-Host "`n[2/2] Running pipeline (analyze -> characters -> storyboard -> generate -> render -> export)..." -ForegroundColor Yellow
$resumeArgs = @("cli.py", "resume", $ProjectName, "--backend", $Backend)
if ($UseOllama) {
    $resumeArgs += "--ollama"
}
& $Py @resumeArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$OutFile = Join-Path $PSScriptRoot "output\$ProjectName.mp4"
Write-Host "`n=== DONE ===" -ForegroundColor Green
Write-Host "Output : $OutFile"
