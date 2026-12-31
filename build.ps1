$ErrorActionPreference = "Stop"
cargo build --target wasm32-unknown-unknown --release
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
New-Item -ItemType Directory -Force -Path "pkg" | Out-Null
Copy-Item -Force "target/wasm32-unknown-unknown/release/humanoid.wasm" "pkg/humanoid.wasm"
$size = [math]::Round((Get-Item "pkg/humanoid.wasm").Length / 1024, 1)
Write-Host "Built pkg/humanoid.wasm ($size KB)"
