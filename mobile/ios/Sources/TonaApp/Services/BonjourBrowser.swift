// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import Network
import TonaCore

private final class BonjourServiceResolver: NSObject, NetServiceDelegate, @unchecked Sendable {
    let serviceKey: String
    private let onResolve: @Sendable (String, String, String, String?, Int, [String: String]) -> Void
    private let onFail: @Sendable (String) -> Void

    init(
        serviceKey: String,
        onResolve: @escaping @Sendable (String, String, String, String?, Int, [String: String]) -> Void,
        onFail: @escaping @Sendable (String) -> Void
    ) {
        self.serviceKey = serviceKey
        self.onResolve = onResolve
        self.onFail = onFail
    }

    func netServiceDidResolveAddress(_ sender: NetService) {
        let name = sender.name
        let domain = sender.domain
        let hostName = sender.hostName
        let port = sender.port
        let txt = sender.txtRecordData()
            .map { BonjourEndpointBuilder.parseTXTRecord(NetService.dictionary(fromTXTRecord: $0)) } ?? [:]
        sender.stop()
        onResolve(serviceKey, name, domain, hostName, port, txt)
    }

    func netService(_ sender: NetService, didNotResolve errorDict: [String: NSNumber]) {
        sender.stop()
        onFail(serviceKey)
    }
}

@MainActor
public final class BonjourBrowser: ObservableObject {
    @Published public private(set) var discoveredServers: [ServerEndpoint] = []
    @Published public private(set) var isSearching: Bool = false

    private var browser: NWBrowser?
    private var activeServiceKeys: Set<String> = []
    private var resolvingServices: [String: NetService] = [:]
    private var resolvers: [String: BonjourServiceResolver] = [:]
    private var resolvedByKey: [String: ServerEndpoint] = [:]
    private let queue = DispatchQueue(label: "com.tobiasnawa.tona.mobile.bonjour")

    public init() {}

    public func start() {
        stop()
        let descriptor = NWBrowser.Descriptor.bonjour(type: "_tona._tcp", domain: "local.")
        let parameters = NWParameters()
        parameters.includePeerToPeer = true

        let nwBrowser = NWBrowser(for: descriptor, using: parameters)
        nwBrowser.stateUpdateHandler = { [weak self, weak nwBrowser] state in
            Task { @MainActor in
                guard let self, let nwBrowser, self.browser === nwBrowser else { return }
                switch state {
                case .ready:
                    self.isSearching = true
                case .failed, .cancelled:
                    self.isSearching = false
                default:
                    break
                }
            }
        }
        nwBrowser.browseResultsChangedHandler = { [weak self, weak nwBrowser] results, _ in
            Task { @MainActor in
                guard let self, let nwBrowser, self.browser === nwBrowser else { return }
                self.handleResults(results)
            }
        }
        browser = nwBrowser
        isSearching = true
        nwBrowser.start(queue: queue)
    }

    public func stop() {
        browser?.stateUpdateHandler = nil
        browser?.browseResultsChangedHandler = nil
        browser?.cancel()
        browser = nil
        for service in resolvingServices.values {
            service.delegate = nil
            service.stop()
        }
        resolvingServices.removeAll()
        resolvers.removeAll()
        resolvedByKey.removeAll()
        activeServiceKeys.removeAll()
        discoveredServers = []
        isSearching = false
    }

    private func handleResults(_ results: Set<NWBrowser.Result>) {
        var currentKeys: Set<String> = []
        for result in results {
            guard case let .service(name, type, domain, _) = result.endpoint else { continue }
            let key = "\(name)|\(type)|\(domain)"
            currentKeys.insert(key)
            if resolvedByKey[key] == nil && resolvingServices[key] == nil {
                resolveService(key: key, name: name, type: type, domain: domain)
            }
        }

        let removedKeys = activeServiceKeys.subtracting(currentKeys)
        for key in removedKeys {
            resolvingServices[key]?.delegate = nil
            resolvingServices[key]?.stop()
            resolvingServices.removeValue(forKey: key)
            resolvers.removeValue(forKey: key)
            resolvedByKey.removeValue(forKey: key)
        }
        activeServiceKeys = currentKeys
        publishDiscoveredServers()
    }

    private func resolveService(key: String, name: String, type: String, domain: String) {
        let service = NetService(domain: domain, type: type, name: name)
        let resolver = BonjourServiceResolver(
            serviceKey: key,
            onResolve: { [weak self] serviceKey, svcName, svcDomain, hostName, port, txt in
                Task { @MainActor [weak self] in
                    self?.handleResolved(
                        key: serviceKey,
                        name: svcName,
                        domain: svcDomain,
                        hostName: hostName,
                        port: port,
                        txtRecord: txt
                    )
                }
            },
            onFail: { [weak self] serviceKey in
                Task { @MainActor [weak self] in
                    self?.handleResolveFailure(key: serviceKey)
                }
            }
        )
        service.delegate = resolver
        service.schedule(in: .main, forMode: .common)
        resolvingServices[key] = service
        resolvers[key] = resolver
        service.resolve(withTimeout: 5.0)
    }

    private func handleResolved(
        key: String,
        name: String,
        domain: String,
        hostName: String?,
        port: Int,
        txtRecord: [String: String]
    ) {
        resolvingServices[key]?.delegate = nil
        resolvingServices.removeValue(forKey: key)
        resolvers.removeValue(forKey: key)
        guard activeServiceKeys.contains(key) else { return }
        guard let endpoint = BonjourEndpointBuilder.makeEndpoint(
            name: name,
            domain: domain,
            hostName: hostName,
            port: port,
            txtRecord: txtRecord
        ) else {
            return
        }
        resolvedByKey[key] = endpoint
        publishDiscoveredServers()
    }

    private func handleResolveFailure(key: String) {
        resolvingServices[key]?.delegate = nil
        resolvingServices.removeValue(forKey: key)
        resolvers.removeValue(forKey: key)
    }

    private func publishDiscoveredServers() {
        discoveredServers = resolvedByKey.values.sorted {
            $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending
        }
    }
}
