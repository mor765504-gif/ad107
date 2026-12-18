# Read-only hardware inventory; no administrator privileges or system changes.
$ErrorActionPreference = 'Stop'
Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, BuildNumber
Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors
Get-CimInstance Win32_BaseBoard | Select-Object Manufacturer, Product, Version
Get-CimInstance Win32_BIOS | Select-Object SMBIOSBIOSVersion
Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, PNPDeviceID
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=name,pci.device_id,pci.sub_device_id,vbios_version,driver_version,memory.total,power.limit,temperature.gpu,clocks.current.graphics,pcie.link.gen.current,pcie.link.width.current --format=csv
    if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi inventory failed' }
} else { Write-Warning 'nvidia-smi not found' }
