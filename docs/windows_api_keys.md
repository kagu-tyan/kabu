# Windows API credentials

Create two separate OpenAI API keys: one for the FX trader and one for Kabuchat. Do not reuse the KaguChan VPS key or paste keys in chat, Git, commands, or logs.

From the kabu repository, run once per purpose:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\save_trader_api_key.ps1 -Purpose Trader
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\save_trader_api_key.ps1 -Purpose Chat
```

Enter each key at the hidden prompt. Windows DPAPI encrypts each key for the current Windows user on this computer, storing separate files under `%LOCALAPPDATA%\KaguTrader\keys`, outside the repositories and OneDrive desktop. Use `-Replace` only when intentionally rotating a key. Run the trader and Kabuchat as the same Windows user. These files are not intended to be copied to other users or computers.

The trader retains explicit `OPENAI_API_KEY` / `LLM_API_KEY` overrides for existing automation; otherwise it reads `trader.dpapi`. Kabuchat's updated launcher uses only its own explicit `KABUCHAT_OPENAI_API_KEY` override or `chat.dpapi`. It does not fall back to the trader key. Close old PowerShell windows after setup to avoid stale session overrides. Check any persistent overrides separately. No model or base URL settings are changed.
