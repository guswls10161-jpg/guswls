$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$app = Join-Path $PSScriptRoot 'RdlControl.exe'
if (!(Test-Path -LiteralPath $app -PathType Leaf)) { throw 'Run build.ps1 first.' }
$label = 'RDL Studio ' + [char]0xAD00 + [char]0xB9AC
$desktop = [Environment]::GetFolderPath('DesktopDirectory')
$file = Join-Path $desktop ($label + '.lnk')
$shell = New-Object -ComObject WScript.Shell
$link = $shell.CreateShortcut($file)
if ((Test-Path -LiteralPath $file) -and ($link.TargetPath -ne $app)) {
    throw 'An unrelated shortcut has the same name.'
}
$link.WorkingDirectory = $root
$link.TargetPath = $app
$link.Description = 'RDL Studio - service, AI and sharing controls'
$link.IconLocation = "$app,0"
$link.WindowStyle = 1
$link.Save()
$test = $shell.CreateShortcut($file)
if ($test.TargetPath -ne $app -or $test.WorkingDirectory -ne $root) {
    throw 'Shortcut validation failed.'
}
Write-Output $file
