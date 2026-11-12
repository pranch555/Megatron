import Foundation
import Network
import os

/// Talks to amr_status.py on the Jetson: a GET for what is online, and a POST to start or
/// stop the AMR software. Nothing here can move a wheel. Driving is on the AMR map's page.
struct JetsonClient: Sendable {
    static let statusPort = 8091

    struct RunReply: Decodable, Sendable {
        let ok: Bool
        let reason: String
    }

    enum Knock: Sendable {
        case open       // something is listening
        case refused    // nothing on this port, which still proves the machine is up
        case silent     // no answer at all
    }

    private static let session: URLSession = {
        let c = URLSessionConfiguration.ephemeral
        c.timeoutIntervalForRequest = 1.5
        c.timeoutIntervalForResource = 2.0
        c.waitsForConnectivity = false
        c.requestCachePolicy = .reloadIgnoringLocalCacheData
        return URLSession(configuration: c)
    }()

    func status(host: String) async throws -> AMRStatus {
        var c = URLComponents()
        c.scheme = "http"
        c.host = host
        c.port = Self.statusPort
        c.path = "/api/status"
        guard let url = c.url else { throw URLError(.badURL) }
        let (data, response) = try await Self.session.data(from: url)
        guard (response as? HTTPURLResponse)?.statusCode == 200 else {
            throw URLError(.badServerResponse)
        }
        return try JSONDecoder().decode(AMRStatus.self, from: data)
    }

    /// Start or stop the AMR software. Returns at once: the state shows on the next polls.
    func run(host: String, action: String, drive: Bool, token: String) async -> RunReply {
        var c = URLComponents()
        c.scheme = "http"
        c.host = host
        c.port = Self.statusPort
        c.path = "/api/run"
        guard let url = c.url else { return RunReply(ok: false, reason: "That address is not valid.") }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if !token.isEmpty { request.setValue(token, forHTTPHeaderField: "X-Megatron-Token") }
        request.httpBody = try? JSONSerialization.data(withJSONObject: ["action": action, "drive": drive])
        do {
            let (data, _) = try await Self.session.data(for: request)
            return try JSONDecoder().decode(RunReply.self, from: data)
        } catch {
            return RunReply(ok: false, reason: "No answer from the Jetson.")
        }
    }

    /// Open a TCP connection and close it again, with no request. Used only when
    /// the status service does not answer. It is not an HTTP GET because the console
    /// prints every GET it receives in the operator's terminal (CLAUDE.md 36.2).
    func knock(host: String, port: Int, timeout: TimeInterval = 1.0) async -> Knock {
        guard let p = NWEndpoint.Port(rawValue: UInt16(clamping: port)) else { return .silent }
        let connection = NWConnection(host: NWEndpoint.Host(host), port: p, using: .tcp)
        let queue = DispatchQueue(label: "megatron.knock")
        let done = OSAllocatedUnfairLock(initialState: false)
        return await withCheckedContinuation { (cont: CheckedContinuation<Knock, Never>) in
            let finish: @Sendable (Knock) -> Void = { result in
                let first = done.withLock { (fired: inout Bool) -> Bool in
                    defer { fired = true }
                    return !fired
                }
                guard first else { return }
                connection.cancel()
                cont.resume(returning: result)
            }
            connection.stateUpdateHandler = { state in
                switch state {
                case .ready:
                    finish(.open)
                case .waiting(let error), .failed(let error):
                    if case .posix(let code) = error, code == .ECONNREFUSED {
                        finish(.refused)
                    } else if case .failed = state {
                        finish(.silent)
                    }
                default:
                    break
                }
            }
            connection.start(queue: queue)
            queue.asyncAfter(deadline: .now() + timeout) { finish(.silent) }
        }
    }
}
