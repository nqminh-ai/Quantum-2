param(
    [switch]$InstallV3Sdk,
    [switch]$RunLiveAudit,
    [int]$LiveSecondsPerChannel = 30
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
Set-Location -LiteralPath $ProjectRoot

function Test-Tcp443 {
    param([string]$HostName)
    $client = [System.Net.Sockets.TcpClient]::new()
    try {
        $task = $client.ConnectAsync($HostName, 443)
        return $task.Wait(5000) -and $client.Connected
    }
    catch {
        return $false
    }
    finally {
        $client.Dispose()
    }
}

$HostsToCheck = @(
    "fc-data.ssi.com.vn",
    "api.ssi.com.vn",
    "stream.ssi.com.vn"
)
$Network = foreach ($HostName in $HostsToCheck) {
    [pscustomobject]@{
        host = $HostName
        tcp_443 = Test-Tcp443 -HostName $HostName
    }
}
$Network | Format-Table -AutoSize
if ($Network.tcp_443 -contains $false) {
    Write-Error "SSI outbound TCP 443 is unavailable. Fix firewall/VPN/proxy before retrying R2."
}

python archive/vn/scripts/configure_ssi.py status
if ($LASTEXITCODE -ne 0) {
    throw "No SSI credential profile is configured."
}

if ($InstallV3Sdk) {
    python -m pip install "ssi-sdk>=3.0.3,<4"
    if ($LASTEXITCODE -ne 0) { throw "ssi-sdk installation failed." }
}

python archive/vn/scripts/vn_phase0_probe_ssi.py
$ProbeExit = $LASTEXITCODE
python archive/vn/scripts/ssi_r2_doctor.py

if ($RunLiveAudit) {
    python archive/vn/scripts/ssi_live_audit.py --duration-per-channel $LiveSecondsPerChannel
    python archive/vn/scripts/vn_phase0_probe_ssi.py
    python archive/vn/scripts/ssi_r2_doctor.py
}

exit $ProbeExit
