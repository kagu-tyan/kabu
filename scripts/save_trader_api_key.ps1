[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('Trader','Chat')]
    [string]$Purpose,
    [switch]$Replace
)
$ErrorActionPreference = 'Stop'
if ($env:OS -ne 'Windows_NT' -or -not $env:LOCALAPPDATA) {
    throw 'This setup requires the Windows user account that runs the apps.'
}
$dir = Join-Path $env:LOCALAPPDATA 'KaguTrader\keys'
$file = Join-Path $dir ($Purpose.ToLowerInvariant() + '.dpapi')
if ((Test-Path -LiteralPath $file) -and -not $Replace) {
    throw 'A saved credential already exists. Use -Replace only to intentionally change it.'
}
$secure = Read-Host "Enter the separate OpenAI API key for $Purpose (hidden)" -AsSecureString
$ptr = [IntPtr]::Zero
try {
    $ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    $plain = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr)
    if ($plain -cnotmatch '^sk-[A-Za-z0-9_-]{12,}$') {
        throw 'Unexpected API key format. Nothing saved.'
    }
    $encrypted = ConvertFrom-SecureString -SecureString $secure
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
    $tmp = Join-Path $dir ([Guid]::NewGuid().ToString('N') + '.tmp')
    try {
        [IO.File]::WriteAllText($tmp, $encrypted, [Text.Encoding]::ASCII)
        if (Test-Path -LiteralPath $file) {
            if (-not $Replace) { throw 'Saved credential already exists.' }
            $backup = $tmp + '.bak'
            [IO.File]::Replace($tmp, $file, $backup)
            Remove-Item -LiteralPath $backup -Force
        } else {
            [IO.File]::Move($tmp, $file)
        }
    } finally {
        if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Force }
    }
    Write-Host "SAVED $Purpose credential (Windows user DPAPI). Key not displayed."
} finally {
    if ($ptr -ne [IntPtr]::Zero) { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr) }
    $plain = $null
    $secure.Dispose()
}
