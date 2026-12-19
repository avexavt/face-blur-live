# Launcher for face_blur_live.py. A local .python-path file can point to a
# specific interpreter; otherwise "python" from PATH is used.
$python = 'python'
$pathFile = Join-Path $PSScriptRoot '.python-path'
if (Test-Path -LiteralPath $pathFile) {
    $configured = (Get-Content -LiteralPath $pathFile -Raw).Trim()
    if ($configured) { $python = $configured }
}
& $python (Join-Path $PSScriptRoot 'face_blur_live.py') @args
exit $LASTEXITCODE
