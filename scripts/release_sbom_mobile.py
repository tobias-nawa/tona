# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""SPDX 2.3 SBOM builder for mobile-vX.Y.Z releases."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SbomHelpers:
    """Shared SPDX helper callbacks supplied by release_sbom."""

    purl_ref: Callable[[str], list[dict]]
    spdx_id: Callable[[str, str], str]
    sha256_of: Callable[[Path], str]
    parse_android_packages: Callable[[Path], list[dict]]


@dataclass(frozen=True)
class MobileSbomRequest:
    """Inputs for a mobile-vX.Y.Z SPDX 2.3 document."""

    version: str
    commit: str
    created: str
    repo_root: Path
    repo: str = "tobias-nawa/tona"
    assets_dir: Path | None = None


def _mobile_artifact_packages(req: MobileSbomRequest, tag: str, helpers: SbomHelpers) -> list[dict]:
    if req.assets_dir is None or not req.assets_dir.is_dir():
        return []
    artifacts: list[dict] = []
    for path in sorted(req.assets_dir.iterdir()):
        if not path.is_file() or path.is_symlink() or path.suffix not in (".apk", ".aab"):
            continue
        aid = helpers.spdx_id("asset", f"mobile-{path.name}")
        artifacts.append(
            {
                "SPDXID": aid,
                "name": path.name,
                "versionInfo": req.version,
                "downloadLocation": f"https://github.com/{req.repo}/releases/download/{tag}/{path.name}",
                "filesAnalyzed": False,
                "licenseConcluded": "MIT",
                "licenseDeclared": "MIT",
                "checksums": [{"algorithm": "SHA256", "checksumValue": helpers.sha256_of(path)}],
                "comment": f"platform=android mobile release {path.suffix.lstrip('.')}",
            }
        )
    return artifacts


def build_mobile_sbom(req: MobileSbomRequest, helpers: SbomHelpers) -> dict:
    """Build an SPDX 2.3 SBOM covering Android release artifacts and Gradle dependencies."""
    tag = f"mobile-v{req.version}"
    root_id = "SPDXRef-Tona-Mobile-Release"
    root_pkg = {
        "SPDXID": root_id,
        "name": "tona-mobile",
        "versionInfo": req.version,
        "downloadLocation": f"https://github.com/{req.repo}/releases/tag/{tag}",
        "filesAnalyzed": False,
        "licenseConcluded": "MIT",
        "licenseDeclared": "MIT",
        "supplier": "Person: Tobias Nawa",
        "externalRefs": helpers.purl_ref(f"pkg:github/{req.repo}@{tag}"),
        "comment": f"Built from commit {req.commit}",
    }
    artifacts = _mobile_artifact_packages(req, tag, helpers)
    deps = helpers.parse_android_packages(req.repo_root)
    relationships: list[dict] = [
        {"spdxElementId": "SPDXRef-DOCUMENT", "relationshipType": "DESCRIBES", "relatedSpdxElement": root_id}
    ]
    for art in artifacts:
        relationships.append(
            {"spdxElementId": root_id, "relationshipType": "CONTAINS", "relatedSpdxElement": art["SPDXID"]}
        )
    for dep in deps:
        relationships.append(
            {"spdxElementId": root_id, "relationshipType": "DEPENDS_ON", "relatedSpdxElement": dep["SPDXID"]}
        )
    return {
        "spdxVersion": "SPDX-2.3",
        "dataLicense": "CC0-1.0",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": f"tona-mobile-v{req.version}",
        "documentNamespace": f"https://github.com/{req.repo}/releases/tag/{tag}/tona-mobile-v{req.version}-sbom.spdx.json",
        "creationInfo": {
            "created": req.created,
            "creators": ["Tool: tona-release-sbom-1.0", "Organization: Tona"],
        },
        "packages": [root_pkg, *artifacts, *deps],
        "relationships": relationships,
    }
