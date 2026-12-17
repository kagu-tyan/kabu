"""Read the dedicated trader key protected by Windows user DPAPI; never log it."""
import os
from pathlib import Path
import re
import subprocess
import sys

# No secret is passed as a command-line argument; stdout is captured in memory.
_READ = r"""$ErrorActionPreference='Stop'
$p=Join-Path $env:LOCALAPPDATA 'KaguTrader\keys\trader.dpapi'
$s=ConvertTo-SecureString ([IO.File]::ReadAllText($p).Trim())
$b=[IntPtr]::Zero
try {
  $b=[Runtime.InteropServices.Marshal]::SecureStringToBSTR($s)
  [Console]::Out.Write([Runtime.InteropServices.Marshal]::PtrToStringBSTR($b))
} finally {
  if ($b -ne [IntPtr]::Zero) {[Runtime.InteropServices.Marshal]::ZeroFreeBSTR($b)}
  $s.Dispose()
}"""


def read_trader_key():
    if sys.platform != "win32" or not os.environ.get("LOCALAPPDATA"):
        return None
    file=Path(os.environ["LOCALAPPDATA"])/"KaguTrader"/"keys"/"trader.dpapi"
    if not file.is_file():
        return None
    powershell=Path(os.environ.get("SystemRoot",r"C:\Windows"))/"System32"/"WindowsPowerShell"/"v1.0"/"powershell.exe"
    try:
        r=subprocess.run([str(powershell),"-NoLogo","-NoProfile","-NonInteractive","-Command",_READ],
                         capture_output=True,text=True,timeout=10,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    except (OSError,subprocess.SubprocessError):
        raise RuntimeError("Cannot read saved Windows trader key. Re-save with scripts/save_trader_api_key.ps1.") from None
    key=r.stdout.strip() if r.returncode==0 else ""
    if not re.fullmatch(r"sk-[A-Za-z0-9_-]{12,}",key):
        raise RuntimeError("Cannot decrypt or validate saved Windows trader key. Re-save it with -Purpose Trader -Replace.")
    return key
