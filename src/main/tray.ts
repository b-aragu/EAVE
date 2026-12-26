import { Menu, Tray, app, nativeTheme } from "electron";
import { APP_NAME } from "@shared/branding";
import type { EyeContactState } from "@shared/eyeContact";
import { IPC } from "@shared/ipc";
import { getTrayIconImage } from "./appIcon";
import { safeSendToWebContents } from "./safeIpc";
import { eyeContactManager } from "./video/eyeContactManager";
import {
  getControlWindow,
  showControlWindow,
  toggleClickThrough,
  toggleOverlay,
  togglePanicHide,
} from "./windows";

let tray: Tray | null = null;
let themeListenerAttached = false;
let lastEyeContactActive = false;
let lastEyeContactState: EyeContactState = "disconnected";

function buildTrayMenu(): Menu {
  const eyeItems: Electron.MenuItemConstructorOptions[] =
    lastEyeContactActive || lastEyeContactState === "active"
      ? [
          { type: "separator" },
          { label: "Eye Contact: Active (Camera On)", enabled: false },
          {
            label: "Pause Eye Contact",
            click: () => {
              void eyeContactManager.stop();
            },
          },
        ]
      : [];

  return Menu.buildFromTemplate([
    {
      label: `Show ${APP_NAME}`,
      click: () => showControlWindow(),
    },
    {
      label: "Hide / Restore All (Panic)",
      click: () => togglePanicHide(),
    },
    {
      label: "Toggle Floating Assistant",
      click: () => toggleOverlay(),
    },
    {
      label: "Toggle Click-Through (Ctrl+Shift+C)",
      click: () => toggleClickThrough(),
    },
    {
      label: "Answer Now",
      click: () => safeSendToWebContents(getControlWindow()?.webContents, IPC.hotkeyAnswer),
    },
    ...eyeItems,
    { type: "separator" },
    {
      label: `Quit ${APP_NAME}`,
      click: () => app.quit(),
    },
  ]);
}

export function updateTrayEyeContactState(state: EyeContactState, active: boolean): void {
  if (state === lastEyeContactState && active === lastEyeContactActive) return;
  lastEyeContactState = state;
  lastEyeContactActive = active;
  if (!tray || tray.isDestroyed()) return;
  tray.setContextMenu(buildTrayMenu());
}

const onThemeUpdated = (): void => {
  if (!tray || tray.isDestroyed()) return;
  tray.setImage(getTrayIconImage());
};

export function createTray(): Tray {
  if (tray) return tray;

  tray = new Tray(getTrayIconImage());
  tray.setToolTip(`${APP_NAME} — Click to show or hide`);
  tray.setContextMenu(buildTrayMenu());
  tray.on("click", () => showControlWindow());

  if (process.platform === "win32" && !themeListenerAttached) {
    nativeTheme.on("updated", onThemeUpdated);
    themeListenerAttached = true;
  }

  return tray;
}

export function destroyTray(): void {
  if (themeListenerAttached) {
    nativeTheme.removeListener("updated", onThemeUpdated);
    themeListenerAttached = false;
  }
  tray?.destroy();
  tray = null;
}
