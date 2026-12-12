param(
    # pip 的 site-packages 目录。仓库本身不再是 Python 项目，必须显式指向一个
    # 临时环境（取完 DLL 即可删除），应用运行时不依赖 Python。
    [string]$SitePackages = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$RuntimeDir = Join-Path $PSScriptRoot "..\runtime"
$BackupDir = Join-Path $RuntimeDir "directml_backup"

if ([string]::IsNullOrWhiteSpace($SitePackages)) {
    $candidate = Join-Path $RepoRoot ".trt-env\Lib\site-packages"
    if (Test-Path $candidate) {
        $SitePackages = $candidate
    } else {
        throw @"
未指定 -SitePackages。CUDA / TensorRT 的 DLL 需要从 pip 包里取出来，请先建一个临时环境：

  uv venv .trt-env
  uv pip install --python .trt-env\Scripts\python.exe onnxruntime-gpu tensorrt-cu13-libs nvidia-cudnn-cu13
  .\native\scripts\sync_trt_runtime.ps1 -SitePackages .trt-env\Lib\site-packages
  Remove-Item -Recurse -Force .trt-env
"@
    }
}

$SitePackages = (Resolve-Path $SitePackages).Path
Write-Host "SitePackages: $SitePackages"

New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null

# 1. Backup existing DirectML DLLs if present (so user can switch back anytime)
if ((Test-Path (Join-Path $RuntimeDir "DirectML.dll")) -or (Test-Path (Join-Path $RuntimeDir "onnxruntime.dll"))) {
    if (-not (Test-Path (Join-Path $RuntimeDir "onnxruntime_providers_cuda.dll"))) {
        New-Item -ItemType Directory -Force -Path $BackupDir | Out-Null
        Get-ChildItem -Path $RuntimeDir -Filter "*.dll" | Copy-Item -Destination $BackupDir -Force
        Write-Host "Backed up DirectML runtime DLLs to $BackupDir"
    }
}

# Remove stale DirectML.dll from active runtime dir when switching to CUDA+TensorRT
Remove-Item -Path (Join-Path $RuntimeDir "DirectML.dll") -ErrorAction SilentlyContinue

function Link-OrCopyDll($SrcPath, $DstDir) {
    $DstPath = Join-Path $DstDir (Split-Path $SrcPath -Leaf)
    if (Test-Path $DstPath) { Remove-Item -Force $DstPath }
    try {
        New-Item -ItemType HardLink -Path $DstPath -Target $SrcPath | Out-Null
    } catch {
        Copy-Item -Path $SrcPath -Destination $DstPath -Force
    }
}

# 2. Link ONNX Runtime GPU (CUDA + TensorRT providers)
$OrtCapi = Join-Path $SitePackages "onnxruntime\capi"
if (-not (Test-Path (Join-Path $OrtCapi "onnxruntime_providers_tensorrt.dll"))) {
    throw "onnxruntime-gpu not found in $OrtCapi. Install it into the temporary env: uv pip install --python .trt-env\Scripts\python.exe onnxruntime-gpu"
}
Get-ChildItem -Path $OrtCapi -Filter "*.dll" | ForEach-Object { Link-OrCopyDll $_.FullName $RuntimeDir }

# 3. Link TensorRT 10 runtime DLLs (tensorrt-cu13-libs)
$TrtLibs = Join-Path $SitePackages "tensorrt_libs"
if (-not (Test-Path (Join-Path $TrtLibs "nvinfer_10.dll"))) {
    throw "TensorRT 10 DLLs not found in $TrtLibs."
}
Get-ChildItem -Path $TrtLibs -Filter "*.dll" | ForEach-Object { Link-OrCopyDll $_.FullName $RuntimeDir }

# 4. Link cuDNN 9 runtime DLLs (nvidia-cudnn-cu13)
$CudnnBin = Join-Path $SitePackages "nvidia\cudnn\bin"
if (-not (Test-Path (Join-Path $CudnnBin "cudnn64_9.dll"))) {
    throw "cuDNN 9 DLLs not found in $CudnnBin."
}
Get-ChildItem -Path $CudnnBin -Filter "*.dll" | ForEach-Object { Link-OrCopyDll $_.FullName $RuntimeDir }

# 5. Link CUDA 13 cuBLAS / NVRTC DLLs installed alongside cuDNN/TensorRT
foreach ($sub in @("nvidia\cu13\bin\x86_64", "nvidia\cublas\bin", "nvidia\cuda_nvrtc\bin")) {
    $dir = Join-Path $SitePackages $sub
    if (Test-Path $dir) {
        Get-ChildItem -Path $dir -Filter "*.dll" | ForEach-Object { Link-OrCopyDll $_.FullName $RuntimeDir }
    }
}

Write-Host "Synced ONNX Runtime GPU + TensorRT 10 + cuDNN 9 DLLs into ${RuntimeDir}:"
Get-ChildItem -Path $RuntimeDir -Filter "*.dll" | Select-Object Name, @{Name="MB";Expression={[math]::Round($_.Length/1MB, 1)}} | Format-Table -AutoSize
