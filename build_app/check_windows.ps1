# Tries the packaged app the way a new user would meet it: no Python, a folder and user name with foreign letters.
#   pwsh build_app/check_windows.ps1 <folder with Mouse.exe> <folder with box.jpg, voice.wav, test.mouse> <folder for the results>
param([string]$App, [string]$Samples, [string]$Results)
$ErrorActionPreference = "Stop"
$failures = @()
function Check([string]$what, [bool]$good) {
    Write-Host ("{0}  {1}" -f $(if ($good) { "ok    " } else { "FAILED" }), $what)
    if (-not $good) { $script:failures += $what }
}
New-Item -ItemType Directory -Force $Results | Out-Null
$Results = (Resolve-Path $Results).Path

# A computer with nothing but Windows
$env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
Get-ChildItem env: | Where-Object Name -Match "python|^pip|^QT_" | ForEach-Object { Remove-Item "env:$($_.Name)" }
Check "no Python can be found" (-not (Get-Command python, python3 -ErrorAction SilentlyContinue))

$place = Join-Path $env:SystemDrive "Test Můj हिन्दी ગુજરાતી"
New-Item -ItemType Directory -Force "$place\temp", "$place\data" | Out-Null
Move-Item $App "$place\Mouse"
Copy-Item "$Samples\box.jpg" "$place\मेरा डिब्बा.jpg"
Copy-Item "$Samples\voice.wav" "$place\hlas můj.wav"
Copy-Item "$Samples\test.mouse" "$place\Krabička મારું.mouse"
$env:TEMP = $env:TMP = "$place\temp"
$env:APPDATA = $env:LOCALAPPDATA = "$place\data"
$cli, $gui, $tools = "$place\Mouse\mouse-cli.exe", "$place\Mouse\Mouse.exe", "$place\Mouse\_internal\bin\windows"

Write-Host "`n--- FFmpeg can make every kind of video"
$encoders = & "$tools\ffmpeg.exe" -hide_banner -encoders | Out-String
foreach ($name in "prores_ks", "libvpx-vp9", "libopus", "pcm_s16le", " aac ", "h264_mf", "libopenh264") { Check $name ($encoders -match $name) }
Check "the licence is LGPL" ((& "$tools\ffmpeg.exe" -hide_banner -L | Out-String) -match "Lesser General Public")

Write-Host "`n--- Videos from the command line"
$clock = [Diagnostics.Stopwatch]::StartNew()
& $cli --project "$place\Krabička મારું.mouse" --quality 720p --out "$place\वीडियो.mov" "$place\video ž.webm" "$place\વિડિઓ.mp4" "$place\obrázek.png" | Tee-Object -Variable said
Check "exporting a project ended well ($([int]$clock.Elapsed.TotalSeconds) s)" ($LASTEXITCODE -eq 0)
Check "the lip sync worked" (-not ($said | Select-String "lip sync failed"))
$sound = [double](& "$tools\ffprobe.exe" -v error -show_entries format=duration -of csv=p=0 "$place\hlas můj.wav")
$number = 0
foreach ($file in "वीडियो.mov", "video ž.webm", "વિડિઓ.mp4") {
    $number++
    $made = Test-Path "$place\$file"
    $length = if ($made) { [double](& "$tools\ffprobe.exe" -v error -show_entries format=duration -of csv=p=0 "$place\$file") } else { 0 }
    Check ("{0} is as long as the voice ({1:n3} s and {2:n3} s)" -f $file, $length, $sound) ([Math]::Abs($length - $sound) -lt 0.05)
    if ($made -and $number -gt 1) { Copy-Item "$place\$file" "$Results\video-$number$([IO.Path]::GetExtension($file))" }
}
& $cli --shrink "$place\वीडियो.mov" --out "$place\malé छोटा.webm"
Check "a large video becomes a small WebM" ($LASTEXITCODE -eq 0)
& $cli --shrink "$place\वीडियो.mov" --format mask --out "$place\malé छोटा.mp4"
Check "a large video becomes a video and a mask" ($LASTEXITCODE -eq 0 -and (Test-Path "$place\malé छोटा_color.mp4") -and (Test-Path "$place\malé छोटा_mask.mp4") -and (Test-Path "$place\वीडियो.mov"))
if (Test-Path "$place\obrázek.png") { Copy-Item "$place\obrázek.png" "$Results\picture.png" } else { Check "the picture was made" $false }

Write-Host "`n--- The window"
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
try { Set-DisplayResolution -Width 1920 -Height 1080 -Force } catch { Write-Host "The screen size could not be changed." }
function Photograph([string]$name) {
    $screen = [Windows.Forms.SystemInformation]::VirtualScreen
    $picture = [Drawing.Bitmap]::new($screen.Width, $screen.Height)
    [Drawing.Graphics]::FromImage($picture).CopyFromScreen($screen.Location, [Drawing.Point]::Empty, $screen.Size)
    $picture.Save("$Results\$name.png")
}
$started = Start-Process $gui -PassThru
Start-Sleep -Milliseconds 6000; Photograph "1-start"
Start-Sleep 6; Photograph "2-home"
$started.Refresh()
Check "the window is open" (-not $started.HasExited -and $started.MainWindowHandle -ne 0)
if (-not $started.HasExited) {
    $windows = Add-Type -Name Windows -PassThru -MemberDefinition '[DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr window, int how);'
    $windows::ShowWindow($started.MainWindowHandle, 3) | Out-Null; Start-Sleep 2; Photograph "2-maximised"
    $windows::ShowWindow($started.MainWindowHandle, 9) | Out-Null; Start-Sleep 1
    (New-Object -ComObject WScript.Shell).AppActivate($started.Id) | Out-Null; Start-Sleep 1
    [Windows.Forms.SendKeys]::SendWait("^,"); Start-Sleep 2; Photograph "3-settings"
    [Windows.Forms.SendKeys]::SendWait("{ESC}"); Start-Sleep 1
    $files = $started.Modules.FileName
    $strange = $files | Where-Object { $_ -notlike "$place\*" -and $_ -notlike "$env:SystemRoot\*" -and $_ -notlike "*\Windows Defender\*" }
    Check "every part comes from the app or from Windows $strange" (-not $strange)
    # Not every computer has Microsoft's C++ files, so the app must bring its own.
    $borrowed = $files | Where-Object { $_ -like "$env:SystemRoot\*" -and $_ -match "msvcp140|vcruntime140|concrt140|vcomp140" }
    Check "the app brings its own C++ files $borrowed" (-not $borrowed)
    Write-Host ("Memory: {0:n0} MB" -f ($started.WorkingSet64 / 1MB))
    $started.CloseMainWindow() | Out-Null
    Check "the window closes" $started.WaitForExit(10000)
}
$started = Start-Process $gui -ArgumentList "`"$place\Krabička મારું.mouse`"" -PassThru
Start-Sleep 25; Photograph "4-project"
$started.Refresh()
Check "a project opens" (-not $started.HasExited -and $started.MainWindowTitle -match "Krabi")
if (-not $started.HasExited) {
    $started.CloseMainWindow() | Out-Null
    Check "the window closes again" $started.WaitForExit(10000)
}
if (-not $started.HasExited) { $started.Kill() }

Write-Host "`n--- A real face"
# This test computer has no graphics card, so Mesa draws in software, only for this check.
$pretend = Join-Path (Split-Path $cli) "opengl32.dll"
if (Test-Path "$Samples\opengl32sw.dll") { Copy-Item "$Samples\opengl32sw.dll" $pretend }
Copy-Item "$Samples\me.mp4" "$place\já मैं.mp4"
$clock.Restart()
& $cli --photo "$place\मेरा डिब्बा.jpg" --video "$place\já मैं.mp4" --quality 720p --out "$Results\real.webm" "$Results\real.png"
Check "a video of a person talks on the object ($([int]$clock.Elapsed.TotalSeconds) s)" ($LASTEXITCODE -eq 0 -and (Test-Path "$Results\real.webm"))
& $cli --check-live 3 | Tee-Object -Variable said
Check "test pictures go to Spout" ($LASTEXITCODE -eq 0 -and "$said" -match "Spout")
Remove-Item $pretend -ErrorAction SilentlyContinue

Write-Host "`n--- Cutting out a photo"
$system = Get-CimInstance Win32_OperatingSystem
Write-Host ("This computer has {0:n1} GB of memory and {1:n1} GB with its page file." -f ($system.TotalVisibleMemorySize / 1MB), ($system.TotalVirtualMemorySize / 1MB))
$clock.Restart()
& $cli --photo "$place\मेरा डिब्बा.jpg" --audio "$place\hlas můj.wav" --quality 720p --out "$Results\cut-out.png"
Check "the object was cut out ($([int]$clock.Elapsed.TotalSeconds) s)" ($LASTEXITCODE -eq 0 -and (Test-Path "$Results\cut-out.png"))
# Mouse.exe has no console, but must still tell the window what went wrong.
$ask = [Diagnostics.ProcessStartInfo]::new($gui)
foreach ($word in "--find-object", "no such model", "x.npy", "x.png") { $ask.ArgumentList.Add($word) }
$ask.RedirectStandardError = $true
$helper = [Diagnostics.Process]::Start($ask)
$reading = $helper.StandardError.ReadToEndAsync(); if (-not $helper.WaitForExit(30000)) { $helper.Kill(); $helper.WaitForExit() }
$said = $reading.Result
Check "the window's helper can report a problem" ($helper.ExitCode -ne 0 -and $said.Length -gt 0)

Write-Host "`n--- What was left behind"
Check "no temporary files" (-not (Get-ChildItem "$place\temp" -Filter "mouse-*"))
$logs = Get-ChildItem "$place\data" -Recurse -Filter "mouse.log*"
$logs | ForEach-Object { Copy-Item $_ "$Results\$($_.Name).txt"; Get-Content $_ -Encoding utf8 }
Check "no errors in the log" ($logs -and -not ($logs | Select-String "ERROR|CRITICAL"))
Move-Item "$place\Mouse" $App

if ($failures) { Write-Host "`n$($failures.Count) checks failed."; exit 1 }
Write-Host "`nEverything works."
