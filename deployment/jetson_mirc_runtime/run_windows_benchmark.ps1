$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
python "$ScriptDir\run_jetson_benchmark.py" --package-dir "$ScriptDir" @args
