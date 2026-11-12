import Foundation

// What the home screen says, and nothing about how it draws it, so all of it can
// be tested without a phone (MegatronTests/StatusTests.swift).

/// One row's state, from amr_status.py. "off" is not "unknown": off is a statement
/// about the part, unknown says it could not be checked.
enum RowState: String, Sendable, Equatable {
    case on, off, warn, fault, unknown

    var word: String {
        switch self {
        case .on: "Online"
        case .off: "Offline"
        case .warn: "Check"
        case .fault: "Problem"
        case .unknown: "Unknown"
        }
    }
}

extension RowState: Decodable {
    /// A newer Jetson may send a state this build has never heard of. That must
    /// read as unknown and must not fail the whole answer.
    init(from decoder: any Decoder) throws {
        let raw = (try? decoder.singleValueContainer().decode(String.self)) ?? ""
        self = RowState(rawValue: raw) ?? .unknown
    }
}

struct StatusRow: Decodable, Identifiable, Equatable, Sendable {
    let id: String
    let name: String
    let group: String
    let state: RowState
    let detail: String
}

struct PortLink: Decodable, Equatable, Sendable {
    let port: Int
    let up: Bool
    let locked: Bool?
}

/// Start and stop for the AMR software, as amr_status.py reports it.
struct RunInfo: Decodable, Equatable, Sendable {
    let control: Bool
    let state: String
    let armed: Bool?
    let message: String?
}

struct AMRStatus: Decodable, Equatable, Sendable {
    struct Links: Decodable, Equatable, Sendable {
        let map: PortLink
        let twin: PortLink
    }
    let host: String?
    let rows: [StatusRow]
    let links: Links
    let simulated: Bool?
    /// Optional, so a service too old to offer it simply shows no buttons.
    let run: RunInfo?
}

/// What the start and stop card shows. Only ever from a fresh answer: a button that acts
/// on what the Jetson said a minute ago could stop the wrong run.
enum RunCard: Equatable, Sendable {
    case hidden
    case stopped(message: String?)
    case busy(String)
    case running(armed: Bool?, simulated: Bool, message: String?)

    static func from(_ run: RunInfo?, simulated: Bool) -> RunCard {
        guard let run, run.control else { return .hidden }
        switch run.state {
        case "stopped": return .stopped(message: run.message)
        case "starting": return .busy("Starting the AMR software")
        case "stopping": return .busy("Stopping the AMR software")
        case "running": return .running(armed: run.armed, simulated: simulated, message: run.message)
        default: return .hidden
        }
    }
}

/// Where the search for the Jetson stands.
enum Phase: Equatable, Sendable {
    case searching
    case live(host: String)
    /// The machine answers on some port but the status service does not.
    case noService(host: String, mapOpen: Bool, twinOpen: Bool)
    case unreachable
}

enum PortState: Equatable, Sendable {
    case up, down, unknown
}

struct HomeState: Equatable {
    struct Group: Identifiable, Equatable {
        let name: String
        let rows: [StatusRow]
        var id: String { name }
    }

    /// One poll a second, so 3 s is two answers missed in a row. Past this nothing
    /// on the screen may still claim to be online (CLAUDE.md 26.1: silence on the
    /// wire looks the same as working unless something says otherwise).
    static let freshSeconds: TimeInterval = 3.0

    static let defaultMapPort = 8080
    static let defaultTwinPort = 8090

    let headline: String
    let subline: String
    let groups: [Group]
    let online: Int
    let total: Int
    let problems: Int
    let map: PortState
    let twin: PortState
    let mapLocked: Bool
    let mapPort: Int
    let twinPort: Int
    let host: String?
    let isLive: Bool
    let run: RunCard

    /// Shown before the Jetson has ever answered, so the parts asked about are on
    /// screen and plainly not known yet. The real list comes from the Jetson;
    /// tests/test_amr_status.py pins these ids against amr_status.py's.
    static let placeholders: [StatusRow] = [
        ("lidar", "LiDAR"), ("encoders", "Encoders"), ("board", "Motor board"),
        ("battery", "Battery"), ("gimbal", "Gimbal"), ("camera", "Camera"),
    ].map {
        StatusRow(id: $0.0, name: $0.1, group: "Hardware", state: .unknown,
                  detail: "Waiting for the Jetson.")
    } + [
        StatusRow(id: "node", name: "AMR software", group: "Software", state: .unknown,
                  detail: "Waiting for the Jetson."),
    ]

    static func make(phase: Phase, last: AMRStatus?, age: TimeInterval?) -> HomeState {
        let mapPort = last?.links.map.port ?? defaultMapPort
        let twinPort = last?.links.twin.port ?? defaultTwinPort

        // The only case in which a row may say what it says.
        if case .live(let host) = phase, let status = last, let age, age <= freshSeconds {
            let online = status.rows.filter { $0.state == .on }.count
            let problems = status.rows.filter { $0.state == .fault }.count
            var bits = ["Jetson at \(host), \(pathName(host))."]
            if problems > 0 { bits.append(problems == 1 ? "1 problem." : "\(problems) problems.") }
            if status.simulated == true { bits.append("This is the SIMULATOR, not the real AMR.") }
            return HomeState(
                headline: "\(online) of \(status.rows.count) online",
                subline: bits.joined(separator: " "),
                groups: grouped(status.rows), online: online, total: status.rows.count,
                problems: problems,
                map: status.links.map.up ? .up : .down,
                twin: status.links.twin.up ? .up : .down,
                mapLocked: status.links.map.locked == true,
                mapPort: mapPort, twinPort: twinPort, host: host, isLive: true,
                run: RunCard.from(status.run, simulated: status.simulated == true))
        }

        // Everything else: no row keeps its colour.
        let rows: [StatusRow]
        if let status = last, let age {
            let heard = "Last heard \(Int(age)) s ago: "
            rows = status.rows.map {
                StatusRow(id: $0.id, name: $0.name, group: $0.group, state: .unknown,
                          detail: heard + $0.state.word + ".")
            }
        } else {
            rows = placeholders
        }

        let headline: String, subline: String, map: PortState, twin: PortState
        let host: String?
        switch phase {
        case .searching:
            (headline, subline, map, twin, host) = ("Looking for the Jetson", "One moment.",
                                                    .unknown, .unknown, nil)
        case .live(let h):
            (headline, subline, map, twin, host) = (
                "Lost touch with the Jetson",
                "It was at \(h). Trying again.", .unknown, .unknown, h)
        case .noService(let h, let mapOpen, let twinOpen):
            (headline, subline, map, twin, host) = (
                "The Jetson is on, but its status service is not",
                "On the Jetson: systemctl --user start amr-status",
                mapOpen ? .up : .down, twinOpen ? .up : .down, h)
        case .unreachable:
            (headline, subline, map, twin, host) = (
                "Can't reach the Jetson",
                "Is it powered on? This phone needs the same Wi-Fi, or Tailscale on. "
                    + "Also check Local Network for Megatron in iPhone Settings.",
                .down, .down, nil)
        }
        return HomeState(headline: headline, subline: subline, groups: grouped(rows),
                         online: 0, total: rows.count, problems: 0, map: map, twin: twin,
                         mapLocked: false, mapPort: mapPort, twinPort: twinPort, host: host,
                         isLive: false, run: .hidden)
    }

    /// Groups in the order they first appear in the rows, rows in the order sent.
    static func grouped(_ rows: [StatusRow]) -> [Group] {
        var names: [String] = []
        for r in rows where !names.contains(r.group) { names.append(r.group) }
        return names.map { name in Group(name: name, rows: rows.filter { $0.group == name }) }
    }

    /// How this address is reached, in words. 100.64.0.0/10 is what Tailscale hands
    /// out (the same test as webserver._addr_label).
    static func pathName(_ host: String) -> String {
        let parts = host.split(separator: ".").compactMap { Int($0) }
        if parts.count == 4, parts[0] == 100, (64...127).contains(parts[1]) { return "over Tailscale" }
        if host == "127.0.0.1" || host == "localhost" { return "on this machine" }
        return "on the local network"
    }
}

/// The frontend's twins, in theme.js's order and with its paths.
enum Twin: String, CaseIterable, Identifiable, Sendable {
    case warehouse, weld, room

    var id: String { rawValue }
    var path: String { "/\(rawValue == "warehouse" ? "twin" : rawValue)/" }
    var label: String {
        switch self {
        case .warehouse: "Warehouse twin"
        case .weld: "Weld twin"
        case .room: "Room twin"
        }
    }
}

enum Page: Equatable, Sendable {
    case map
    case twin(Twin)
}

enum Pages {
    /// The address of a frontend page.
    ///
    /// `shutter=1` makes theme.js raise its roller door on arrival, the same as
    /// walking through a door on the doors page. `megatron_twin` carries the chosen
    /// twin because the map and the twins are different origins with separate
    /// storage (CLAUDE.md 31.3).
    static func url(_ page: Page, host: String, home: HomeState, chosen: Twin, token: String) -> URL? {
        var c = URLComponents()
        c.scheme = "http"
        c.host = host
        var items = [URLQueryItem(name: "shutter", value: "1"),
                     URLQueryItem(name: "megatron_twin", value: chosen.rawValue)]
        switch page {
        case .map:
            c.port = home.mapPort
            c.path = "/"
            if !token.isEmpty { items.append(URLQueryItem(name: "token", value: token)) }
        case .twin(let t):
            c.port = home.twinPort
            c.path = t.path
        }
        c.queryItems = items
        return c.url
    }

    /// Is this the doors page? In the app the doors are the home screen, so a tap on
    /// the Megatron button comes back here instead of opening them. Only the twin
    /// server's root counts: `/` on the map's port is the map itself.
    static func isDoors(_ url: URL, twinPort: Int) -> Bool {
        guard url.port == twinPort else { return false }
        return ["", "/", "/home", "/home/"].contains(url.path)
    }
}

/// What the user can set. Launch arguments land here too (`-hosts 127.0.0.1`).
enum Prefs {
    /// The Jetson's Wi-Fi address and its Tailscale address, the one that does not
    /// move when DHCP does (CLAUDE.md 28.2). Tried in this order.
    static let defaultHosts = ["10.0.0.233", "100.91.139.105"]

    static var hostsText: String {
        get { UserDefaults.standard.string(forKey: "hosts") ?? defaultHosts.joined(separator: ", ") }
        set { UserDefaults.standard.set(newValue, forKey: "hosts") }
    }

    static var hosts: [String] {
        let parsed = parseHosts(hostsText)
        return parsed.isEmpty ? defaultHosts : parsed
    }

    static var token: String {
        get { UserDefaults.standard.string(forKey: "token") ?? "" }
        set { UserDefaults.standard.set(newValue, forKey: "token") }
    }

    /// Forgiving about what gets typed or pasted: "http://10.0.0.233:8080/, x" is
    /// two addresses. The ports come from the Jetson, never from here.
    static func parseHosts(_ text: String) -> [String] {
        var seen: [String] = []
        for piece in text.split(whereSeparator: { ", \n\t".contains($0) }) {
            var s = String(piece)
            if let r = s.range(of: "://") { s = String(s[r.upperBound...]) }
            if let slash = s.firstIndex(of: "/") { s = String(s[..<slash]) }
            if let colon = s.firstIndex(of: ":") { s = String(s[..<colon]) }
            if !s.isEmpty, !seen.contains(s) { seen.append(s) }
        }
        return seen
    }
}
