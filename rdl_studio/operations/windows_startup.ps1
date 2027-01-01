param([switch]$Remove, [switch]$TestOnly)
$ErrorActionPreference = "Stop"
$root = Split-Path -Path $PSScriptRoot -Parent
$folder = [Environment]::GetFolderPath("Startup")
if ($TestOnly) { $folder = Join-Path $root "runtime" }
$shortcut = Join-Path $folder "RDL Studio.lnk"
$python = Join-Path $root "runtime\python\pythonw.exe"
$runner = Join-Path $root "run_all.py"
if (!(Test-Path -LiteralPath $python -PathType Leaf) -or !(Test-Path -LiteralPath $runner -PathType Leaf)) {
    throw "Portable runtime missing."
}
$shell = New-Object -ComObject WScript.Shell
$link = $shell.CreateShortcut($shortcut)
if (Test-Path -LiteralPath $shortcut) {
    if ($link.TargetPath -ne $python -or $link.WorkingDirectory -ne $root) {
        throw "A different Studio installation already owns this shortcut. Disable it in its own folder first."
    }
}
if ($Remove) {
    if (Test-Path -LiteralPath $shortcut) { Remove-Item -LiteralPath $shortcut }
    Write-Output "Windows sign-in startup disabled for this copy."
} else {
    $link.TargetPath = $python
    $link.WorkingDirectory = $root
    $link.Arguments = '-B -s -X utf8 "' + $runner + '" supervise'
    $link.Description = "RDL Studio - restore local service and selected sharing mode"
    $link.Save()
    $again = $shell.CreateShortcut($shortcut)
    if ($again.TargetPath -ne $python -or $again.Arguments -ne $link.Arguments) { throw "Shortcut verification failed." }
    Write-Output "Windows sign-in startup enabled for this copy."
}
