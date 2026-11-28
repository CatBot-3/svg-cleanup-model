# Portable Inkscape 1.4.4 for the Inkscape Simplify baseline.
# The .7z build needs no admin rights: it is unpacked into a folder and run from there.
# The archive is checked against the sha256 Inkscape publishes before it is unpacked.
param([string]$Dest = "F:\Inkscape")
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$url = "https://inkscape.org/gallery/item/59503/inkscape-1.4.4_2026-05-05_dcaf3e7-x64_mHK170m.7z"
$sha = "https://media.inkscape.org/media/resources/sigs/inkscape-1.4.4_2026-05-05_dcaf3e7-x64.7z_BKqiyKW.sha256"
New-Item -ItemType Directory -Force $Dest | Out-Null
$arc = Join-Path $Dest "inkscape-1.4.4-x64.7z"
# curl resumes a partial download (-C -) and retries on dropped connections
curl.exe -L --fail --retry 5 --retry-delay 3 -C - -o $arc $url
if ($LASTEXITCODE -ne 0) { throw "download failed (curl exit $LASTEXITCODE)" }
$expected = ([System.Text.Encoding]::ASCII.GetString((Invoke-WebRequest -Uri $sha -UseBasicParsing).Content)).Split(" ")[0].Trim().ToLower()
$actual = (Get-FileHash $arc -Algorithm SHA256).Hash.ToLower()
if ($expected -ne $actual) { throw "sha256 mismatch: expected $expected, got $actual" }
Write-Output "sha256 ok: $actual"
tar -xf $arc -C $Dest
Remove-Item $arc
$exe = Get-ChildItem -Path $Dest -Recurse -Filter inkscape.com | Select-Object -First 1
& $exe.FullName --version
Write-Output "INKSCAPE=$($exe.FullName)"
