// swift-tools-version: 5.9
// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import PackageDescription

let package = Package(
    name: "TonaMobile",
    defaultLocalization: "en",
    platforms: [
        .iOS(.v17),
        .macOS(.v14),
    ],
    products: [
        .library(
            name: "TonaCore",
            targets: ["TonaCore"]
        ),
    ],
    // Zero external dependencies: only official Apple frameworks and Foundation.
    dependencies: [],
    targets: [
        .target(
            name: "TonaCore",
            dependencies: [],
            path: "Sources/TonaCore",
            resources: [
                .process("Resources"),
            ]
        ),
        .testTarget(
            name: "TonaCoreTests",
            dependencies: ["TonaCore"],
            path: "Tests/TonaCoreTests"
        ),
    ]
)
