param([Parameter(Mandatory=$true)][string]$Output,
      [Parameter(Mandatory=$true)][string]$WslStorageDrive)
$ErrorActionPreference = 'Stop'
while ($true) {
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
    [IO.File]::WriteAllText("$Output.tmp", $data)
    if ([IO.File]::Exists($Output)) { [IO.File]::Replace("$Output.tmp", $Output, $null) }
    else { [IO.File]::Move("$Output.tmp", $Output) }
    Start-Sleep -Seconds 2
}
