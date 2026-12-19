$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$venvRoot = Join-Path $repoRoot '.venv'
$python = Join-Path $venvRoot 'Scripts\python.exe'
$hadoopHome = Join-Path $venvRoot 'hadoop334'

if (-not (Test-Path -LiteralPath $python)) {
    throw "Chưa có Python trong $venvRoot"
}
if (-not (Test-Path -LiteralPath (Join-Path $hadoopHome 'bin\winutils.exe'))) {
    throw "Chưa có winutils.exe trong $hadoopHome"
}

$env:VIRTUAL_ENV = $venvRoot
$env:PYSPARK_PYTHON = $python
$env:PYSPARK_DRIVER_PYTHON = $python
$env:HADOOP_HOME = $hadoopHome
$scriptsDir = Join-Path $venvRoot 'Scripts'
if (($env:PATH -split ';') -notcontains $scriptsDir) {
    $env:PATH = "$scriptsDir;$env:PATH"
}
$hadoopBin = Join-Path $hadoopHome 'bin'
if (($env:PATH -split ';') -notcontains $hadoopBin) {
    $env:PATH = "$hadoopBin;$env:PATH"
}

Write-Host "PySpark: $python"
Write-Host "HADOOP_HOME: $hadoopHome"
