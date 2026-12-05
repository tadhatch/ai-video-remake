param([Parameter(Mandatory=$true)][string]$Output,
      [Parameter(Mandatory=$true)][ValidatePattern('^[A-Za-z]:$')][string]$WslStorageDrive,
      [ValidateRange(0, 2147483647)][int]$Samples = 0)
$ErrorActionPreference = 'Stop'
# Resolve both UNC spellings without relying on the default WSL distribution.
if ($Output -notmatch '^\\\\(?:wsl\.localhost|wsl\$)\\(?<Distro>[^\\"]+)\\(?<Path>[^"]+)$') {
    throw 'Output must be an absolute WSL UNC path'
}
$distro = $Matches.Distro
$linuxOutput = '/' + $Matches.Path.Replace('\', '/')
$tempPath = "$Output.$([Guid]::NewGuid().ToString('N')).tmp"
$linuxTemp = $linuxOutput + $tempPath.Substring($Output.Length)
$publish = 'import os,sys; os.replace(sys.argv[1],sys.argv[2])'

$written = 0
try {
    while ($Samples -eq 0 -or $written -lt $Samples) {
        $os = Get-CimInstance Win32_OperatingSystem
        $paging = (Get-CimInstance Win32_PageFileUsage | Measure-Object CurrentUsage -Sum).Sum
        $disk = Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='$WslStorageDrive'"
        if (!$disk) { throw "WSL storage drive was not found" }
        $data = @{
            epoch = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000
            available_bytes = [long]$os.FreePhysicalMemory * 1024
            pagefile_used_bytes = [long]$paging * 1MB
            disk_free_bytes = [long]$disk.FreeSpace
        } | ConvertTo-Json -Compress
        [IO.File]::WriteAllText($tempPath, $data)
        # The temp file and destination share a directory. os.replace does not fall back to copying.
        & wsl.exe --distribution $distro --exec /usr/bin/python3 -c $publish $linuxTemp $linuxOutput
        if ($LASTEXITCODE -ne 0) { throw "Atomic WSL telemetry publication failed (exit $LASTEXITCODE)" }
        $written++
        if ($Samples -eq 0 -or $written -lt $Samples) { Start-Sleep -Seconds 2 }
    }
} finally {
    if ([IO.File]::Exists($tempPath)) { [IO.File]::Delete($tempPath) }
}
