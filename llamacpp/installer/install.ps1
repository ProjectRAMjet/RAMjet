# Adds the RAMjet plugin to llama.cpp folders, or takes it out again.
#   install.cmd                  find llama.cpp on this computer, show what was found, ask, then install and test
#   install.cmd "D:\llama.cpp"   only this folder, or several one after the other. Dropping a folder on it works too
#   install.cmd -Remove          take the plugin out
#   -Yes                         do not ask
# It adds one file, ggml-metal-ramjet.dll, next to llama.cpp's own and changes nothing else. llama.cpp loads backends by
# file name; "metal" only exists on Macs, so on Windows the name is free.
param([switch]$Remove, [switch]$Yes, [Parameter(ValueFromRemainingArguments = $true)][string[]]$Folder)
$ErrorActionPreference = 'Stop'
$name = 'ggml-metal-ramjet.dll'
$source = Join-Path $PSScriptRoot $name
$model = Join-Path $PSScriptRoot 'test.gguf'
$programs = 'llama-server.exe', 'llama-cli.exe', 'llama.exe'

function Find-Llama {
    $dirs = @()
    foreach ($p in $programs) {
        Get-Command $p -All -ErrorAction SilentlyContinue | ForEach-Object {
            $item = Get-Item -LiteralPath $_.Source; $dirs += $item.DirectoryName
            if ($item.Target) { $dirs += Split-Path @($item.Target)[0] }   # winget puts links on the PATH
        }
    }
    Write-Host 'Looking for llama.cpp on your drives. This can take a minute.'
    foreach ($d in [IO.DriveInfo]::GetDrives()) {
        if ($d.DriveType -ne 'Fixed' -or -not $d.IsReady) { continue }
        $dirs += cmd /c "dir /s /b /a-d `"$($d.Name)ggml-base.dll`" 2>nul" | ForEach-Object { Split-Path $_ }
    }
    $skip = [IO.Path]::GetTempPath().TrimEnd('\'), "$env:SystemRoot", "$($env:SystemDrive)\`$Recycle.Bin"
    $dirs | Where-Object { $_ } | Sort-Object -Unique | Where-Object {
        $dir = $_
        -not ($skip | Where-Object { "$dir\".StartsWith("$_\", 'OrdinalIgnoreCase') }) -and ($programs | Where-Object { Test-Path -LiteralPath (Join-Path $dir $_) })
    }
}

# Why the plugin cannot work in this folder, or nothing if it can.
function Get-Obstacle($dir) {
    $has = { param($f) Test-Path -LiteralPath (Join-Path $dir $f) }
    if (-not ($programs | Where-Object { & $has $_ })) { return 'there is no llama.cpp program in it' }
    if (-not (& $has 'ggml.dll') -or -not (& $has 'ggml-base.dll')) { return 'this llama.cpp was built as one piece and cannot load plugins' }
    if (-not (& $has 'ggml-cuda.dll')) { return 'this is not a CUDA build of llama.cpp' }
}

# Runs the test model in this folder's llama-server on one device. Returns the generated tokens and what the plugin said.
function Invoke-Test($dir, $device) {
    $listener = New-Object Net.Sockets.TcpListener ([Net.IPAddress]::Loopback, 0); $listener.Start(); $port = $listener.LocalEndpoint.Port; $listener.Stop()
    $web = New-Object Net.WebClient; $web.Proxy = $null; $url = "http://127.0.0.1:$port"
    # Not Start-Process: it takes [ and ] in folder names for wildcards.
    $start = New-Object Diagnostics.ProcessStartInfo (Join-Path $dir 'llama-server.exe'), "-m `"$model`" --device $device --host 127.0.0.1 --port $port -c 1024 -np 1"
    $start.WorkingDirectory = $dir; $start.UseShellExecute = $false; $start.CreateNoWindow = $true
    $start.RedirectStandardOutput = $start.RedirectStandardError = $true; $start.StandardOutputEncoding = $start.StandardErrorEncoding = [Text.Encoding]::UTF8
    $p = [Diagnostics.Process]::Start($start); $output = $p.StandardOutput.ReadToEndAsync(), $p.StandardError.ReadToEndAsync()
    try {
        $end = (Get-Date).AddSeconds(90); $ready = $false; $tokens = @()
        while (-not $ready) {
            if ($p.HasExited) { throw "llama-server stopped with code $($p.ExitCode)" }
            if ((Get-Date) -gt $end) { throw 'llama-server did not get ready in 90 seconds' }
            try { $ready = $web.DownloadString("$url/health") -match '"ok"' } catch { Start-Sleep -Milliseconds 200 }
        }
        # Short and long prompts use different kernels, and only repeated work is recorded, so ask everything twice.
        foreach ($n in 8, 200, 8, 200) {
            $prompt = (0..($n - 1) | ForEach-Object { 3 + ($_ * $_ * 7 + $n) % 250 }) -join ','
            $web.Headers['Content-Type'] = 'application/json'
            $answer = $web.UploadString("$url/completion", "{`"prompt`":[$prompt],`"n_predict`":32,`"temperature`":0,`"cache_prompt`":false,`"ignore_eos`":true,`"return_tokens`":true}") | ConvertFrom-Json
            if (@($answer.tokens).Count -ne 32) { throw "llama-server returned $(@($answer.tokens | Where-Object { $null -ne $_ }).Count) tokens instead of 32" }
            $tokens += $answer.tokens -join ' '
        }
        $failure = $null
    } catch { $failure = $_.Exception.GetBaseException().Message } finally {
        if (-not $p.HasExited) { $p.Kill() }; $p.WaitForExit()
    }
    $lines = $output | ForEach-Object { $_.Result -split '\r?\n' }
    $said = @($lines | Where-Object { $_ -match 'RAMjet:' } | ForEach-Object { $_ -replace '^.*?RAMjet:', 'RAMjet:' })
    if ($failure) {
        $why = $said | Select-Object -Unique
        if (-not $why) { $why = $lines | Where-Object { $_ -match 'error|invalid|fail|abort' } | Select-Object -First 3 }
        if ($why -match 'invalid device') { $why = 'llama.cpp could not load the plugin' }
        $failure = (@($failure) + $why) -join "`n      "
    }
    [pscustomobject]@{ Tokens = $tokens -join '|'; Said = $said; Failure = $failure }
}

# Without llama-server.exe the plugin can only be loaded, not tested with a model.
function Test-Server($dir) { Test-Path -LiteralPath (Join-Path $dir 'llama-server.exe') }

# Returns why the plugin does not work here, or nothing if it does.
function Test-Plugin($dir) {
    if (-not (Test-Server $dir)) {
        $exe = $programs | Where-Object { Test-Path -LiteralPath (Join-Path $dir $_) } | Select-Object -First 1
        $ErrorActionPreference = 'Continue'; $list = & (Join-Path $dir $exe) --list-devices 2>&1 | Out-String
        if ($list -notmatch 'RAMjet:') { return "llama.cpp did not load it. It said:`n$list" }
        return
    }
    $with = Invoke-Test $dir 'RAMjet'
    if ($with.Failure) { return $with.Failure }
    if (-not ($with.Said -match 'compressed and checked')) { return 'llama.cpp ran, but the plugin did not compress anything' }
    $without = Invoke-Test $dir 'CUDA0'
    if ($without.Failure) { return "llama.cpp does not run without the plugin either: $($without.Failure)" }
    if ($with.Tokens -ne $without.Tokens) { return 'the test model answered differently with and without the plugin' }
}

# Takes the new plugin out and puts the version from before back, if there was one. Returns what it did.
function Undo-Install($target, $old) {
    try {
        if (Test-Path -LiteralPath $target) { Remove-Item -LiteralPath $target -Force }
        if (Test-Path -LiteralPath $old) { Move-Item -LiteralPath $old $target; return 'The version that was there before is back in place.' }
        return 'RAMjet was taken out again.'
    } catch { return "It could not be taken out again. Close llama.cpp and delete $target`n      ($($_.Exception.Message.Trim()))" }
}

function Install-Plugin($dir) {
    $target = Join-Path $dir $name; $n = 1
    while (Test-Path -LiteralPath "$target.old$n") { Remove-Item -LiteralPath "$target.old$n" -Force -ErrorAction SilentlyContinue; $n++ }
    $old = "$target.old$n"; $started = $false
    try {
        if (Test-Path -LiteralPath $target) { Move-Item -LiteralPath $target $old -Force }   # possible even while it is in use
        $started = $true; Copy-Item -LiteralPath $source $target; Unblock-File -LiteralPath $target
    } catch {
        $why = $_.Exception.Message.Trim(); $undone = if ($started) { Undo-Install $target $old } else { 'Nothing was changed.' }
        return "could not write to the folder. If it needs administrator rights, right-click install.cmd and choose 'Run as administrator'.`n      ($why)`n  $undone"
    }
    try { $problem = Test-Plugin $dir } catch { $problem = "the test could not run: $($_.Exception.Message)" }
    if ($problem) { return "$problem`n  $(Undo-Install $target $old)" }
    Remove-Item -LiteralPath $old -Force -ErrorAction SilentlyContinue
}

function Remove-Plugin($dir) {
    try { Remove-Item -LiteralPath (Join-Path $dir $name) -Force } catch { return "could not delete $name. Close llama.cpp and try again.`n      ($($_.Exception.Message.Trim()))" }
    Get-ChildItem -LiteralPath $dir -Filter "$name.old*" | Remove-Item -Force -ErrorAction SilentlyContinue
}

function Confirm-Step($question) {
    if ($Yes) { return $true }
    (Read-Host "$question [Y/n]") -match '^\s*(y|yes)?\s*$'
}

if (-not $Remove) { foreach ($f in $source, $model) { if (-not (Test-Path -LiteralPath $f)) { Write-Host "Missing: $f. Unpack the whole zip first, then run install.cmd from there."; exit 1 } } }
if ($Folder) {
    # In "D:\llama.cpp\" Windows takes \" for a quotation mark that belongs to the name, so separate at those.
    $found = foreach ($f in $Folder | ForEach-Object { $_ -split '"' } | ForEach-Object { $_.Trim() } | Where-Object { $_ }) {
        if (-not (Test-Path -LiteralPath $f)) { Write-Host "There is no folder $f"; exit 1 }
        $item = Get-Item -LiteralPath $f; if ($item.PSIsContainer) { $item.FullName.TrimEnd('\') } else { $item.DirectoryName }
    }
} else { $found = Find-Llama }

if ($Remove) {
    $usable = @($found | Where-Object { Test-Path -LiteralPath (Join-Path $_ $name) })
    if (-not $usable) { Write-Host 'RAMjet is not installed in any llama.cpp folder found.'; exit 0 }
    Write-Host "`nRAMjet is installed in:"
} else {
    $usable = @(); $others = @()
    foreach ($dir in $found) { $why = Get-Obstacle $dir; if ($why) { $others += "  $dir`n      $why" } else { $usable += $dir } }
    if ($others) { Write-Host "`nNot possible here:"; $others | ForEach-Object { Write-Host $_ } }
    if (-not $usable) {
        Write-Host "`nNo llama.cpp was found that can use RAMjet. It needs a Windows CUDA build, for example llama-...-bin-win-cuda-13.5-x64.zip from`nhttps://github.com/ggml-org/llama.cpp/releases. If you have one, drop its folder on install.cmd."
        exit 1
    }
    Write-Host "`nRAMjet can be added to:"
}
$usable | ForEach-Object { Write-Host "  $_" }
if (-not (Confirm-Step "`n$(if ($Remove) { 'Remove' } else { 'Add' }) it$(if ($usable.Count -gt 1) { " in all $($usable.Count) folders" })?")) {
    Write-Host 'Nothing was changed. To choose a folder yourself, drop it on install.cmd.'; exit 0
}

$failed = 0
foreach ($dir in $usable) {
    Write-Host "`n$dir"
    if ($Remove) { $problem = Remove-Plugin $dir } else { Write-Host '  Installing and testing...'; $problem = Install-Plugin $dir }
    if ($problem) { $failed++; Write-Host "  Failed: $problem" }
    elseif ($Remove) { Write-Host '  Removed.' }
    elseif (Test-Server $dir) { Write-Host '  Works: the test model gives the same answers with and without it.' }
    else { Write-Host '  Installed, and llama.cpp loads it. The test with a model needs llama-server.exe, which is not in this folder, so it was skipped.' }
}
if (-not $Remove -and $failed -lt $usable.Count) {
    Write-Host "`nTo use it, add --device RAMjet when you start llama.cpp:`n  llama-server -m your-model.gguf --device RAMjet`nWithout that, llama.cpp runs exactly as before. It helps with BF16, F16 and FP32 models; quantized ones run as usual."
}
exit $(if ($failed) { 1 } else { 0 })
