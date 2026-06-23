param(
    [string]$JetsonHost = "192.168.1.121",
    [int]$Port = 5055,
    [string]$Mode = "paper",
    [string]$Maps = "roundabout,merge,intersection",
    [string]$Densities = "low,medium,high",
    [string]$Seeds = "2026,2027,2028",
    [int]$Duration = 30,
    [double]$Threshold = 0.50,
    [string]$LocalTag = "local_target_matched_30",
    [string]$JetsonTag = "jetson_target_matched_30",
    [switch]$SkipLocal,
    [switch]$SkipJetson
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptDir "..\..")
$MapArgs = $Maps.Split(",") | Where-Object { $_ -ne "" }
$DensityArgs = $Densities.Split(",") | Where-Object { $_ -ne "" }
$SeedArgs = $Seeds.Split(",") | Where-Object { $_ -ne "" }

Set-Location $ProjectRoot

if (-not $SkipLocal) {
    $LocalArgs = @(
        "scripts\run_sumo_hil_experiments.py",
        "--local-inference",
        "--mode", $Mode,
        "--maps"
    )
    $LocalArgs += $MapArgs
    $LocalArgs += "--densities"
    $LocalArgs += $DensityArgs
    $LocalArgs += "--seeds"
    $LocalArgs += $SeedArgs
    $LocalArgs += "--policies"
    $LocalArgs += @("no_warning", "mirc_hil")
    $LocalArgs += "--duration-s"
    $LocalArgs += $Duration
    $LocalArgs += "--threshold"
    $LocalArgs += $Threshold
    $LocalArgs += "--output-tag"
    $LocalArgs += $LocalTag
    python @LocalArgs
}

if (-not $SkipJetson) {
    $JetsonArgs = @(
        "scripts\run_sumo_hil_experiments.py",
        "--server-host", $JetsonHost,
        "--server-port", $Port,
        "--mode", $Mode,
        "--maps"
    )
    $JetsonArgs += $MapArgs
    $JetsonArgs += "--densities"
    $JetsonArgs += $DensityArgs
    $JetsonArgs += "--seeds"
    $JetsonArgs += $SeedArgs
    $JetsonArgs += "--policies"
    $JetsonArgs += @("no_warning", "mirc_hil")
    $JetsonArgs += "--duration-s"
    $JetsonArgs += $Duration
    $JetsonArgs += "--threshold"
    $JetsonArgs += $Threshold
    $JetsonArgs += "--output-tag"
    $JetsonArgs += $JetsonTag
    python @JetsonArgs
}

python scripts\summarize_matched_hil.py --local-tag $LocalTag --jetson-tag $JetsonTag
