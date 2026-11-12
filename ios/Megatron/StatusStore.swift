import Foundation
import Observation

/// Finds the Jetson and keeps asking it what is online, once a second, only while
/// the home screen is on screen. A page that is open has its own connection, and
/// the map's stream is the thing this project has measured load from (CLAUDE.md 38),
/// so nothing here runs behind it.
@MainActor
@Observable
final class StatusStore {
    private(set) var phase: Phase = .searching
    private(set) var last: AMRStatus?
    private var lastAnswer: Date?
    private(set) var now = Date()
    private var misses = 0
    /// Why the last start or stop was refused, in the Jetson's own words.
    private(set) var runError: String?
    private(set) var sending = false

    private let client = JetsonClient()

    /// One dropped answer on Wi-Fi is not a lost Jetson, so search again on the second.
    private static let missesBeforeSearch = 2

    var home: HomeState {
        HomeState.make(phase: phase, last: last, age: lastAnswer.map { now.timeIntervalSince($0) })
    }

    /// Runs until its task is cancelled.
    func run() async {
        while !Task.isCancelled {
            await tick()
            try? await Task.sleep(for: .seconds(1))
        }
    }

    func startSoftware(armed: Bool) async {
        await send("start", drive: armed)
    }

    func stopSoftware() async {
        await send("stop", drive: false)
    }

    private func send(_ action: String, drive: Bool) async {
        guard case .live(let host) = phase, !sending else { return }
        sending = true
        defer { sending = false }
        runError = nil
        let reply = await client.run(host: host, action: action, drive: drive, token: Prefs.token)
        if !reply.ok { runError = reply.reason }
    }

    /// The addresses changed in Settings, so what was found no longer counts.
    func restart() {
        runError = nil
        phase = .searching
        last = nil
        lastAnswer = nil
        misses = 0
    }

    private func tick() async {
        now = Date()
        if case .live(let host) = phase {
            if let status = try? await client.status(host: host) {
                accept(status, host: host)
                return
            }
            now = Date()
            misses += 1
            if misses < Self.missesBeforeSearch { return }
        }
        await search()
        now = Date()
    }

    private func accept(_ status: AMRStatus, host: String) {
        last = status
        lastAnswer = Date()
        now = lastAnswer ?? now
        misses = 0
        phase = .live(host: host)
    }

    /// Ask every address at once, and the first in the user's order that answered
    /// wins, so the direct path is preferred over the tunnel when both work.
    private func search() async {
        let hosts = Prefs.hosts
        let client = self.client
        let answers = await withTaskGroup(of: (Int, AMRStatus?).self) { group in
            for (i, host) in hosts.enumerated() {
                group.addTask { (i, try? await client.status(host: host)) }
            }
            var found: [Int: AMRStatus] = [:]
            for await (i, status) in group {
                if let status { found[i] = status }
            }
            return found
        }
        if let best = answers.keys.min(), let status = answers[best] {
            accept(status, host: hosts[best])
            return
        }
        if let (host, mapOpen, twinOpen) = await machineThatAnswers(hosts) {
            phase = .noService(host: host, mapOpen: mapOpen, twinOpen: twinOpen)
        } else {
            phase = .unreachable
        }
    }

    /// With no status service, is the machine there at all? A refused connection is
    /// an answer: only a running computer can refuse. Port 22 is the one most likely
    /// to be up with nothing else running.
    private func machineThatAnswers(_ hosts: [String]) async -> (String, Bool, Bool)? {
        let client = self.client
        let mapPort = last?.links.map.port ?? HomeState.defaultMapPort
        let twinPort = last?.links.twin.port ?? HomeState.defaultTwinPort
        for host in hosts {
            async let ssh = client.knock(host: host, port: 22)
            async let map = client.knock(host: host, port: mapPort)
            async let twin = client.knock(host: host, port: twinPort)
            let results = await (ssh, map, twin)
            let all = [results.0, results.1, results.2]
            if all.contains(where: { if case .silent = $0 { false } else { true } }) {
                return (host, isOpen(results.1), isOpen(results.2))
            }
        }
        return nil
    }

    private func isOpen(_ knock: JetsonClient.Knock) -> Bool {
        if case .open = knock { true } else { false }
    }
}
