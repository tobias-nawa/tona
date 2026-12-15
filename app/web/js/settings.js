// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Settings category panels loader: Devices, Backup & Restore, and About & Licenses.
import { AboutLicenses } from "./about-licenses.js";
import { BackupPanel } from "./backup.js";
import { DevicesPanel } from "./devices.js";

export class SettingsPanels {
  constructor() {
    this.devices = new DevicesPanel();
    this.backup = new BackupPanel();
    this.about = new AboutLicenses();
  }

  load(pairedDevice = false) {
    this.devices.load();
    if (!pairedDevice) {
      this.backup.load();
    }
    this.about.load();
  }
}
