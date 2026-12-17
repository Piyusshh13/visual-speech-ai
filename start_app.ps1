$container = "visual-speech-ai"
$healthUrl = "http://127.0.0.1:8000/health"
$appUrl = "http://127.0.0.1:8000"

Write-Host "Starting Visual Speech AI..." -ForegroundColor Cyan

docker start $container

if ($LASTEXITCODE -ne 0) {
    Write-Host "Docker startup failed." -ForegroundColor Red
    exit 1
}

Write-Host "Waiting for AI models to initialize..."

$timer = [System.Diagnostics.Stopwatch]::StartNew()

while ($timer.Elapsed.TotalSeconds -lt 600) {

    try {
        $response = Invoke-RestMethod `
            -Uri $healthUrl `
            -TimeoutSec 3 `
            -ErrorAction Stop

        if ($response.status -eq "healthy" -and
            $response.model_loaded -eq $true) {

            $timer.Stop()

            Write-Host "Application is ready!" -ForegroundColor Green

            Write-Host "Startup time: $([math]::Round($timer.Elapsed.TotalSeconds, 2)) seconds"

            Start-Process $appUrl

            exit 0
        }
    }
    catch {
        # Server is not ready yet
    }

    $running = docker inspect --format '{{.State.Running}}' $container

    if ($running -ne "true") {
        Write-Host "Container stopped unexpectedly." -ForegroundColor Red
        docker logs --tail 30 $container
        exit 1
    }

    Write-Host "Initializing models... $([int]$timer.Elapsed.TotalSeconds)s"

    Start-Sleep -Seconds 3
}

Write-Host "Startup timed out. Check Docker logs." -ForegroundColor Red
docker logs --tail 30 $container
exit 1