#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Archive and optionally upload the iOS/iPadOS companion app (TonaApp + TonaShareExtension) to Apple TestFlight / App
# Store Connect from macOS. Requires Xcode 26+ (iOS 26 SDK) and xcodegen.
#
#   DEVELOPMENT_TEAM=<TEAM_ID> scripts/ios-testflight.sh [--archive-only] [--team <TEAM_ID>]
#       [--out-dir <DIR>] [--export-options <PLIST>]
#       [--api-key-path <P8>] [--api-key-id <ID>] [--api-issuer-id <UUID>]
#
# Team IDs and App Store Connect API keys are read from flags or environment variables and never written into tracked
# files. ExportOptions-AppStore.plist is copied into the temporary build directory before injecting teamID.
set -euo pipefail

die() { printf 'ios-testflight: %s\n' "$*" >&2; exit 1; }

usage() {
    cat <<'EOF'
Usage: scripts/ios-testflight.sh [options]

Options:
  --team <TEAM_ID>          Apple Developer Team ID (or set DEVELOPMENT_TEAM)
  --archive-only            Generate project and build .xcarchive without uploading
  --unsigned                Build an unsigned Release .xcarchive for dry-run verification (implies --archive-only)
  --out-dir <DIR>           Working directory for archive and export (default: <repo>/work/tmp/ios-testflight)
  --export-options <PLIST>  Export options template (default: mobile/ios/ExportOptions-AppStore.plist)
  --api-key-path <P8>       App Store Connect API .p8 key file (or set ASC_KEY_PATH)
  --api-key-id <ID>         App Store Connect API key ID (or set ASC_KEY_ID)
  --api-issuer-id <UUID>    App Store Connect API issuer UUID (or set ASC_ISSUER_ID)
  -h, --help                Show this help text
EOF
}

repo=$(cd "$(dirname "$0")/.." && pwd)
ios_dir="$repo/mobile/ios"
out_dir="$repo/work/tmp/ios-testflight"
export_template="$ios_dir/ExportOptions-AppStore.plist"
team="${DEVELOPMENT_TEAM:-}"
api_key_path="${ASC_KEY_PATH:-}"
api_key_id="${ASC_KEY_ID:-}"
api_issuer_id="${ASC_ISSUER_ID:-}"
archive_only=0
unsigned=0

while [ $# -gt 0 ]; do
    case $1 in
    --team)
        [ $# -ge 2 ] || die "--team requires a value"
        team=$2
        shift 2
        ;;
    --archive-only)
        archive_only=1
        shift
        ;;
    --unsigned)
        unsigned=1
        archive_only=1
        shift
        ;;
    --out-dir)
        [ $# -ge 2 ] || die "--out-dir requires a value"
        out_dir=$2
        shift 2
        ;;
    --export-options)
        [ $# -ge 2 ] || die "--export-options requires a value"
        export_template=$2
        shift 2
        ;;
    --api-key-path)
        [ $# -ge 2 ] || die "--api-key-path requires a value"
        api_key_path=$2
        shift 2
        ;;
    --api-key-id)
        [ $# -ge 2 ] || die "--api-key-id requires a value"
        api_key_id=$2
        shift 2
        ;;
    --api-issuer-id)
        [ $# -ge 2 ] || die "--api-issuer-id requires a value"
        api_issuer_id=$2
        shift 2
        ;;
    -h | --help)
        usage
        exit 0
        ;;
    *)
        die "unknown option: $1 (pass --help for usage)"
        ;;
    esac
done

[ "$(uname -s)" = Darwin ] || die "this script requires macOS with Xcode"
command -v xcodegen >/dev/null 2>&1 || die "xcodegen not found (install with: brew install xcodegen)"
command -v xcodebuild >/dev/null 2>&1 || die "xcodebuild not found (install Xcode from the App Store)"
[ -f "$export_template" ] || die "export options template not found: $export_template"
[ -f "$ios_dir/project.yml" ] || die "XcodeGen spec not found: $ios_dir/project.yml"

min_xcode_major=26
xcode_version=$(xcodebuild -version 2>/dev/null | awk 'NR==1 && $1=="Xcode" {print $2}')
xcode_major=${xcode_version%%.*}
if [ -n "$xcode_major" ] && [ "$xcode_major" -lt "$min_xcode_major" ] 2>/dev/null; then
    if [ "$archive_only" -eq 1 ] || [ "$unsigned" -eq 1 ]; then
        printf 'ios-testflight: warning: Xcode %s detected; App Store Connect requires Xcode %s+ (iOS %s SDK, effective April 28, 2026)\n' \
            "$xcode_version" "$min_xcode_major" "$min_xcode_major" >&2
    else
        die "App Store Connect uploads require Xcode ${min_xcode_major}+ (iOS ${min_xcode_major} SDK, effective April 28, 2026); found Xcode ${xcode_version}"
    fi
fi

auth_args=()
sign_args=()
if [ "$unsigned" -eq 1 ]; then
    sign_args=(
        CODE_SIGNING_ALLOWED=NO
        CODE_SIGNING_REQUIRED=NO
        "CODE_SIGNING_IDENTITY="
    )
else
    [ -n "$team" ] || die "DEVELOPMENT_TEAM is not set (pass --team <TEAM_ID> or export DEVELOPMENT_TEAM)"
    if [ -n "$api_key_path" ] || [ -n "$api_key_id" ] || [ -n "$api_issuer_id" ]; then
        [ -n "$api_key_path" ] && [ -n "$api_key_id" ] && [ -n "$api_issuer_id" ] || \
            die "set all three of ASC_KEY_PATH, ASC_KEY_ID, and ASC_ISSUER_ID (or none for Xcode account login)"
        [ -f "$api_key_path" ] || die "App Store Connect API key not found: $api_key_path"
        auth_args=(
            -authenticationKeyPath "$api_key_path"
            -authenticationKeyID "$api_key_id"
            -authenticationKeyIssuerID "$api_issuer_id"
        )
    fi
    sign_args=(
        CODE_SIGN_STYLE=Automatic
        "DEVELOPMENT_TEAM=$team"
        -allowProvisioningUpdates
        "${auth_args[@]}"
    )
fi

mkdir -p "$out_dir"
archive_path="$out_dir/TonaApp.xcarchive"
export_path="$out_dir/export"
rendered_plist="$out_dir/ExportOptions.plist"
rm -rf "$archive_path" "$export_path"

printf 'ios-testflight: generating Xcode project in %s\n' "$ios_dir"
(cd "$ios_dir" && xcodegen generate)

printf 'ios-testflight: archiving TonaApp (Release) -> %s\n' "$archive_path"
xcodebuild archive \
    -project "$ios_dir/TonaMobile.xcodeproj" \
    -scheme TonaApp \
    -configuration Release \
    -destination 'generic/platform=iOS' \
    -archivePath "$archive_path" \
    "${sign_args[@]}"

app_bundle="$archive_path/Products/Applications/TonaApp.app"
app_plist="$app_bundle/Info.plist"
[ -f "$app_plist" ] || die "archived app Info.plist not found: $app_plist"
[ -f "$app_bundle/PrivacyInfo.xcprivacy" ] || die "archived app PrivacyInfo.xcprivacy not found in $app_bundle"
export_exempt=$(/usr/libexec/PlistBuddy -c "Print :ITSAppUsesNonExemptEncryption" "$app_plist" 2>/dev/null || true)
[ "$export_exempt" = "false" ] || die "expected ITSAppUsesNonExemptEncryption=false in archived app Info.plist (got: ${export_exempt:-unset})"

share_bundle="$app_bundle/PlugIns/TonaShareExtension.appex"
share_plist="$share_bundle/Info.plist"
[ -f "$share_plist" ] || die "archived Share Extension Info.plist not found: $share_plist"
[ -f "$share_bundle/PrivacyInfo.xcprivacy" ] || die "archived Share Extension PrivacyInfo.xcprivacy not found in $share_bundle"
share_exempt=$(/usr/libexec/PlistBuddy -c "Print :ITSAppUsesNonExemptEncryption" "$share_plist" 2>/dev/null || true)
[ "$share_exempt" = "false" ] || die "expected ITSAppUsesNonExemptEncryption=false in Share Extension Info.plist (got: ${share_exempt:-unset})"

if [ "$archive_only" -eq 1 ]; then
    printf 'ios-testflight: archive ready at %s (--archive-only; skipping upload)\n' "$archive_path"
    exit 0
fi

# Inject teamID into a disposable copy so the tracked template never holds a personal Team ID.
umask 077
cp "$export_template" "$rendered_plist"
trap 'rm -f "$rendered_plist"' EXIT
/usr/libexec/PlistBuddy -c "Delete :teamID" "$rendered_plist" >/dev/null 2>&1 || true
/usr/libexec/PlistBuddy -c "Add :teamID string $team" "$rendered_plist"

printf 'ios-testflight: exporting and uploading to App Store Connect\n'
xcodebuild -exportArchive \
    -archivePath "$archive_path" \
    -exportPath "$export_path" \
    -exportOptionsPlist "$rendered_plist" \
    -allowProvisioningUpdates \
    "${auth_args[@]}"

printf 'ios-testflight: upload completed (export logs in %s)\n' "$export_path"
