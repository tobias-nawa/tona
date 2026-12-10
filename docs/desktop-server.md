# Install the tona desktop server

Run `tona` on your own Linux, macOS, or Windows computer, then pair the mobile app over your local Wi-Fi network or private HTTPS tunnel.

## Linux (AMD and NVIDIA)

Requires x86-64 Linux with systemd and an AMD Radeon RX 7700 XT / 9060 XT / 9070 / 9070 XT or NVIDIA RTX 30 / 40 / 50 series GPU (8 GB VRAM or more, 16 GB RAM or more).

```sh
curl -fsSL https://github.com/tobias-nawa/tona/releases/latest/download/install.sh | sh
```

The installer verifies signatures and SHA-256 checksums before running and installs into your user directory without root access.

## macOS (Apple silicon)

Requires a Mac with Apple silicon (M1 to M5), macOS 15 or newer, and 16 GB RAM or more. No Homebrew or Xcode is needed.

```sh
curl -fsSL https://github.com/tobias-nawa/tona/releases/latest/download/install.sh | sh
```

Official macOS binaries are Developer ID signed and notarized.

## Windows (NVIDIA and AMD)

Requires Windows 11 x64 with an NVIDIA RTX 30 / 40 / 50 series or AMD Radeon RX 7700/7800 XT / 9060 XT / 9070 / R9700 GPU (8 GB VRAM or more).

```powershell
irm https://github.com/tobias-nawa/tona/releases/latest/download/install.ps1 | iex
```

## Pair your mobile device

1. Start the desktop app with `tona app --lan` (or `tona app --server-only --lan` on a headless server).
2. Open **Settings -> Devices** in the desktop app to display a short-lived pairing QR code.
3. Open the `tona` mobile app on your phone or tablet and tap **Scan QR code**, or select your server under **Discovered on local network** (the server advertises `_tona._tcp` over mDNS when `--lan` is active).

No cloud account is needed. All chats, documents, notes, and todos stay on your own machine.

## Privacy and security

- Privacy policy: [PRIVACY.md](../PRIVACY.md)
- Security policy and threat model: [SECURITY.md](../SECURITY.md)
- Full platform and build guide: [docs/install.md](install.md)
