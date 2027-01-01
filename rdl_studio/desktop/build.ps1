param([string]$Output = 'RdlControl.exe')
$ErrorActionPreference = 'Stop'
$framework = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319'
$compiler = Join-Path $framework 'csc.exe'
if (!(Test-Path -LiteralPath $compiler)) { throw 'Windows .NET Framework compiler is missing.' }
Push-Location $PSScriptRoot
try {
    $references = @("System.dll","System.Core.dll","System.Xml.dll","System.Management.dll","Microsoft.CSharp.dll","System.Web.Extensions.dll",
        "WPF\PresentationCore.dll","WPF\PresentationFramework.dll","WPF\WindowsBase.dll","System.Xaml.dll",
        "WPF\UIAutomationTypes.dll","WPF\UIAutomationProvider.dll")
    $options = @('/nologo','/target:winexe','/platform:x64','/codepage:65001','/optimize+','/win32icon:studio.ico',
        '/resource:Dashboard.xaml,Panel.xaml','/resource:mark.png,Mark.png',"/out:$Output")
    foreach($ref in $references){ $options += "/reference:$framework\$ref" }
    & $compiler @options 'ControlPanel.cs'
    if($LASTEXITCODE -ne 0){throw 'Control panel build failed'}
} finally { Pop-Location }
