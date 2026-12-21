# Cross-Platform Privacy, Capture & Audio Architecture

This document records Eave's **legitimate, OS-documented** desktop privacy, capture-protection, overlay windowing, and audio loopback capabilities across Linux (Wayland and X11), Windows 10/11, and macOS.

Eave intentionally does **not** implement covert concealment, anti-proctoring bypasses, capture-hook tampering, process spoofing, or kernel-level stealth. It reports honest, unverified-when-unavailable statuses rather than promising invisibility that the operating system cannot guarantee.

---

## 1. The Five Distinct Privacy Dimensions

Eave keeps these five concerns strictly separate in code and UI:

1. **OS capture exclusion for Eave's own windows** — calling Electron's standard `BrowserWindow.setContentProtection(enable)` where the operating system legitimately supports it, and labeling status as **Requested (unverified)** because Electron cannot independently confirm compositor enforcement.
2. **Preventing Eave from recording or sending unintended content** — explicit mic/system-audio toggles, audio-only native loopback on Linux, per-mode Career Memory controls, external-AI destination indicators (`Local` vs `Cloud`), and zero raw audio files written to disk.
3. **Normal desktop overlay visibility controls** — user-driven show/hide (`Ctrl/Cmd+\`), opacity (`70%–100%`), always-on-top preference (default `true`, toggleable in both Overlay Options and Settings → Privacy), click-through mode with clear recovery (`Ctrl/Cmd+Shift+C`), and multi-monitor clamping.
4. **Live-capture awareness & safe hiding** — hiding the overlay via `X` while audio capture is active prompts to **Pause audio & hide** (stops mic/call capture while keeping the saved transcript) or **Hide only** (keeps capture running with an explicit main-window notice).
5. **Local data & credential protection** — API keys stored exclusively in the main process (encrypted via OS keychain / `safeStorage` when available, with honest plaintext warning when unavailable on Linux without a keyring), `0o600` file permissions, atomic `.bak` writes, CSP-hardened HTML exports, and secret-redacted **Export safe diagnostics**.

---

## 2. Platform Capture & Privacy Capability Matrix

| Capability | Windows 10 (2004+, build ≥ 19041) & Windows 11 | macOS 14 (Sonoma) / 15 (Sequoia)+ | Linux Wayland (GNOME / KDE / Hyprland) | Linux X11 |
| --- | --- | --- | --- | --- |
| **Electron `setContentProtection(true)`** | Requests `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` via DWM; omits window from capture surfaces (may show in first frame before composition cycle). Reported as **Requested (unverified)**. | Sets legacy `NSWindow.sharingType = .none`. Modern **ScreenCaptureKit** pipelines (Chrome, Zoom, OBS, macOS 14/15+) bypass it. Reported as **Partial (unverified)**. | **No effect.** Compositors do not expose a standardized client API to Electron. Reported as **Unavailable**. Users can configure compositor rules manually (e.g. KDE / Hyprland) or share a single window. | **No effect.** Electron's API is a no-op on X11. Reported as **Unavailable**. |
| **OS screen-capture permission model** | No system prompt for standard window exclusion; display capture managed per app. | Requires Screen Recording TCC permission for capturing display/system audio. Permission grant alone does **not** mean capture is actively running. | Controlled per session via XDG Desktop Portal (`org.freedesktop.portal.ScreenCast`). | Unrestricted X11 root-window capture by other X11 clients. |
| **Window vs full-display sharing** | Single-window sharing isolates Eave reliably; DWM exclusion applies to full-display capture after composition. | Single-window sharing isolates Eave reliably; full-display ScreenCaptureKit capture can still include protected windows. | Share a single application window or browser tab rather than the entire monitor. | Share a single application window rather than the entire root screen. |
| **Always-on-top & focusability** | Standard `setAlwaysOnTop(true, "screen-saver")` when enabled (toggleable). Non-focusable mode supported. | Standard `panel` window + `setAlwaysOnTop`. Non-focusable mode and Dock hide supported. | Standard `setAlwaysOnTop` when enabled (toggleable). Focusability stays enabled on Linux so dragging/resizing works cleanly across Wayland & X11. | Standard `setAlwaysOnTop` when enabled (toggleable). Focusability stays enabled on Linux. |
| **System audio loopback** | Via `getDisplayMedia` loopback (screen/window picker prompt). | Requires ScreenCaptureKit display audio grant or a virtual loopback driver (e.g. BlackHole). | **Native audio-only** via `pw-record -P stream.capture.sink=true` (PipeWire) or `parec` (PulseAudio monitor) — **zero screen-share prompt**. | **Native audio-only** via `pw-record` or `parec` sink monitor — zero screen-share prompt. |
| **Credential storage (`safeStorage`)** | Windows DPAPI via Electron `safeStorage`. | macOS Keychain via Electron `safeStorage`. | GNOME Keyring / KWallet via `safeStorage`; falls back to `0o600` plaintext with explicit UI warning when no keyring is unlocked. | Same as Wayland. |
| **Verification status** | **Documented / inferred** (not tested on real Windows hardware in this session). | **Documented / inferred** (not tested on real macOS hardware in this session). | **Verified on real Linux host** (Electron, PipeWire `pw-record`, GNOME/Wayland detection, unencrypted-keyring warning). | Unit-tested via `detectPlatformCapabilities`; not tested on a live X11 session here. |

---

## 3. Official Documentation Sources

- Electron `BrowserWindow.setContentProtection(enable)`: https://www.electronjs.org/docs/latest/api/browser-window#winsetcontentprotectionenable
- Microsoft Win32 `SetWindowDisplayAffinity` (`WDA_EXCLUDEFROMCAPTURE` / `WDA_MONITOR`): https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-setwindowdisplayaffinity
- Apple `NSWindow.sharingType` & ScreenCaptureKit behavior: https://developer.apple.com/documentation/appkit/nswindow/sharingtype and https://developer.apple.com/documentation/screencapturekit
- Electron `safeStorage`: https://www.electronjs.org/docs/latest/api/safe-storage

---

## 4. Audio & Device Support Matrix

| Behaviour | Linux (PipeWire / PulseAudio) | Windows 10/11 | macOS |
| --- | --- | --- | --- |
| Microphone capture | WebRTC `getUserMedia` + selectable device ID + VAD | WebRTC `getUserMedia` + selectable device ID + VAD | WebRTC `getUserMedia` + selectable device ID + VAD |
| System / call audio | Native `pw-record` / `parec` (`16 kHz` mono `s16le`, fixed `Float32Array` buffer, `SIGTERM` → `SIGKILL` teardown) | `getDisplayMedia` audio loopback fallback (explains screen-share prompt) | `getDisplayMedia` / virtual loopback fallback (explains requirement) |
| Device disconnect handling | `devicechange` iterates all channels (`continue` on missing stream); `pw-record` unexpected exit emits disconnect status | `track.onended` + `devicechange` listener | `track.onended` + `devicechange` listener |
| Sample rate conversion | Resampled to `16 kHz` mono PCM before VAD/STT | Resampled to `16 kHz` mono PCM before VAD/STT | Resampled to `16 kHz` mono PCM before VAD/STT |
| Teardown on crash/reload | `resetSenderResources` stops `systemAudioManager`, cancels Whisper/TTS, aborts STT/LLM, and resets overlay state | Same main-process cleanup | Same main-process cleanup |

---

## 5. Screen-Sharing Awareness & Limitations

- Eave does **not** hook or inspect other applications' capture pipelines, nor does it assume screen sharing is active just because a permission exists.
- Eave surfaces its own live privacy state clearly: active mic/system channels, `Local` vs `Cloud` destination, active provider and model, retention mode, and honest capture-exclusion status.
- When hiding the overlay while listening is active, Eave prompts the user to choose **Pause audio & hide**, **Hide only**, or **Cancel**, and explicitly states that collected transcript text remains saved locally.
- On Linux Wayland without an unlocked keyring, Eave displays a clear warning that API keys fall back to `0o600` local file storage rather than implying OS encryption.
