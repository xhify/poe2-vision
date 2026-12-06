$ErrorActionPreference = "Stop"
$Version = "1.22.1"
$RuntimeDir = Join-Path $PSScriptRoot "..\runtime"
New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null

$ZipPath = Join-Path $RuntimeDir "ort-dml-$Version.zip"
$Url = "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime.DirectML/$Version"
Write-Host "Downloading Microsoft.ML.OnnxRuntime.DirectML $Version..."
Invoke-WebRequest -Uri $Url -OutFile $ZipPath

$ExtractDir = Join-Path $RuntimeDir "_extract"
if (Test-Path $ExtractDir) { Remove-Item -Recurse -Force $ExtractDir }
Expand-Archive -Path $ZipPath -DestinationPath $ExtractDir -Force

$NativeDir = Join-Path $ExtractDir "runtimes\win-x64\native"
Get-ChildItem -Path $NativeDir -Filter "*.dll" | Copy-Item -Destination $RuntimeDir -Force

Remove-Item -Recurse -Force $ExtractDir
Remove-Item -Force $ZipPath
Write-Host "ONNX Runtime DirectML DLLs installed into $RuntimeDir:"
Get-ChildItem -Path $RuntimeDir -Filter "*.dll" | Select-Object Name, Length
