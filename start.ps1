# model-training 控制台启动脚本 (start.ps1)
# 单实例守卫：若端口 8901 已占用，询问是否自动杀旧进程并重启
# 15 秒内无输入则默认取消（C），避免误杀进程。
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

$port = 8901
$timeoutSec = 15

# 检查端口是否已被监听
$listener = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
if ($listener) {
    Write-Host "[WARN] Port $port is already in use - dashboard may already be running." -ForegroundColor Yellow
    Write-Host "       A second instance would fail (port already in use)."

    # 超时读取：模拟 choice /T 15 /D C（15 秒无输入默认取消）
    # 非交互环境（输入被重定向/无 console）时 KeyAvailable 不可用 → 直接默认取消，不报错
    $choice = $null
    $canRead = $true
    try { $null = [Console]::KeyAvailable } catch { $canRead = $false }

    if ($canRead) {
        $deadline = (Get-Date).AddSeconds($timeoutSec)
        Write-Host "[A]uto-kill the process on $port and restart, [C]ancel (default C in $timeoutSec s): " -NoNewline
        while ((Get-Date) -lt $deadline) {
            if ([Console]::KeyAvailable) {
                $key = [Console]::ReadKey($true).Key
                if ($key -eq [ConsoleKey]::A) { $choice = 'A'; break }
                if ($key -eq [ConsoleKey]::C) { $choice = 'C'; break }
            }
            Start-Sleep -Milliseconds 200
        }
        if (-not $choice) { $choice = 'C' }
    } else {
        # 非交互环境：无法等待用户输入，默认取消以保安全
        Write-Host "(non-interactive: defaulting to Cancel)"
        $choice = 'C'
    }

    if ($choice -ne 'A') {
        Write-Host "Cancelled."
        exit 1
    }

    Write-Host "Killing process on port $port..."
    foreach ($conn in $listener) {
        Stop-Process -Id $conn.OwningProcess -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Seconds 1
}

Write-Host "Starting model-training dashboard..."
.venv\Scripts\python.exe -m src.dashboard
