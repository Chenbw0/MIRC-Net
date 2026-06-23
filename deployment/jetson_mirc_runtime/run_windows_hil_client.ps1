param(
    [string]$JetsonHost = "127.0.0.1",
    [int]$Port = 5055,
    [string]$Mode = "paper",
    [string]$Maps = "roundabout,merge,intersection",
    [string]$Densities = "low,medium,high",
    [string]$Seeds = "2026,2027,2028",
    [int]$Duration = 60,
    [string]$OutputTag = "jetson_hil",
    [switch]$Fleet,
    [string]$Penetrations = "0,25,50,100",
    [int]$FleetQueryCap = 4
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptDir "..\..")
$MapArgs = $Maps.Split(",") | Where-Object { $_ -ne "" }
$DensityArgs = $Densities.Split(",") | Where-Object { $_ -ne "" }
$SeedArgs = $Seeds.Split(",") | Where-Object { $_ -ne "" }
$PenetrationArgs = $Penetrations.Split(",") | Where-Object { $_ -ne "" }

Set-Location $ProjectRoot
$ArgsList = @(
    "scripts\run_sumo_hil_experiments.py",
    "--server-host", $JetsonHost,
    "--server-port", $Port,
    "--mode", $Mode,
    "--maps"
)
$ArgsList += $MapArgs
$ArgsList += "--densities"
$ArgsList += $DensityArgs
$ArgsList += "--seeds"
$ArgsList += $SeedArgs
$ArgsList += "--duration-s"
$ArgsList += $Duration
$ArgsList += "--output-tag"
$ArgsList += $OutputTag

if ($Fleet) {
    $ArgsList += "--fleet"
    $ArgsList += "--penetrations"
    $ArgsList += $PenetrationArgs
    $ArgsList += "--fleet-query-cap"
    $ArgsList += $FleetQueryCap
}

python @ArgsList
