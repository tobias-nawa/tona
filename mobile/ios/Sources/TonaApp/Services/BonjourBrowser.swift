// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import Network
import TonaCore

@MainActor
public final class BonjourBrowser: ObservableObject {
    @Published public private(set) var discoveredServers: [ServerEndpoint] = []
    @Published public private(set) var isSearching: Bool = false

    private var browser: NWBrowser?
    private let queue = DispatchQueue(label: "com.tobiasnawa.tona.mobile.bonjour")

    public init() {}

    public func start() {
        stop()
        let descriptor = NWBrowser.Descriptor.bonjour(type: "_tona._tcp", domain: "local.")
        let parameters = NWParameters()
        parameters.includePeerToPeer = true

        let nwBrowser = NWBrowser(for: descriptor, using: parameters)
        nwBrowser.stateUpdateHandler = { [weak self] state in
            Task { @MainActor in
                switch state {
                case .ready:
                    self?.isSearching = true
                case .failed, .cancelled:
                    self?.isSearching = false
                default:
                    break
                }
            }
        }
        nwBrowser.browseResultsChangedHandler = { [weak self] results, _ in
            Task { @MainActor in
                self?.handleResults(results)
            }
        }
        nwBrowser.start(queue: queue)
        browser = nwBrowser
        isSearching = true
    }

    public func stop() {
        browser?.cancel()
        browser = nil
        isSearching = false
    }

    private func handleResults(_ results: Set<NWBrowser.Result>) {
        var resolved: [ServerEndpoint] = []
        for result in results {
            guard case let .service(name, _, domain, _) = result.endpoint else { continue }
            let cleanDomain = domain.hasSuffix(".") ? String(domain.dropLast()) : domain
            let hostSlug = name
                .lowercased()
                .replacingOccurrences(of: " ", with: "-")
                .filter { $0.isLetter || $0.isNumber || $0 == "-" }
            let host = hostSlug.isEmpty ? "tona.\(cleanDomain)" : "\(hostSlug).\(cleanDomain)"
            let urlString = "http://\(host):8667"
            if let url = URL(string: urlString) {
                resolved.append(
                    ServerEndpoint(
                        id: "\(name)-\(cleanDomain)",
                        name: name,
                        baseURL: url,
                        transport: .lan
                    )
                )
            }
        }
        discoveredServers = resolved.sorted { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }
    }
}
