import Foundation
import Testing

@testable import Megatron

// What the home screen is allowed to say. The rule under most of these is CLAUDE.md
// 26.1: silence must not look like working, so nothing stays green once the Jetson
// has stopped answering.

private func row(_ id: String, _ state: RowState, group: String = "Hardware") -> StatusRow {
    StatusRow(id: id, name: id.uppercased(), group: group, state: state, detail: "detail of \(id)")
}

private func status(_ rows: [StatusRow], map: Bool = true, twin: Bool = true,
                    locked: Bool = false, simulated: Bool = false, run: RunInfo? = nil) -> AMRStatus {
    AMRStatus(host: "jetson", rows: rows,
              links: .init(map: PortLink(port: 8080, up: map, locked: locked),
                           twin: PortLink(port: 8090, up: twin, locked: nil)),
              simulated: simulated, run: run)
}

private func run(_ state: String, armed: Bool? = nil, control: Bool = true, message: String? = nil) -> RunInfo {
    RunInfo(control: control, state: state, armed: armed, message: message)
}

private let sample = status([row("lidar", .on), row("encoders", .on), row("gimbal", .off),
                             row("board", .fault), row("node", .on, group: "Software")])

@Suite("Decoding what the Jetson sends")
struct DecodingTests {
    // Copied from a real answer: amr_status.py on the Jetson, 2026-11-04.
    private let real = """
    {"v":1,"t":1793847185.74,"host":"jetson1-desktop",
     "rows":[{"id":"lidar","name":"LiDAR","group":"Hardware","state":"on",
              "detail":"Sending data, 3.0 MB/s."},
             {"id":"gimbal","name":"Gimbal","group":"Hardware","state":"off",
              "detail":"Not connected. Nothing on USB and no server on the Pi."}],
     "links":{"map":{"port":8080,"up":false,"locked":false},"twin":{"port":8090,"up":false}},
     "simulated":false}
    """

    @Test func aRealAnswerDecodes() throws {
        let s = try JSONDecoder().decode(AMRStatus.self, from: Data(real.utf8))
        #expect(s.rows.map(\.state) == [.on, .off])
        #expect(s.links.map.up == false)
        #expect(s.links.twin.locked == nil)
    }

    @Test func aStateFromTheFutureIsUnknownAndDoesNotFailTheAnswer() throws {
        let future = real.replacingOccurrences(of: "\"state\":\"on\"", with: "\"state\":\"brewing\"")
        let s = try JSONDecoder().decode(AMRStatus.self, from: Data(future.utf8))
        #expect(s.rows[0].state == .unknown)
        #expect(s.rows[1].state == .off)
    }

    @Test func extraFieldsAreIgnored() throws {
        let more = real.replacingOccurrences(of: "\"v\":1,", with: "\"v\":2,\"new\":[1,2],")
        #expect(throws: Never.self) { try JSONDecoder().decode(AMRStatus.self, from: Data(more.utf8)) }
    }
}

@Suite("The home screen")
struct HomeStateTests {
    @Test func freshRowsAreShownAsSent() {
        let h = HomeState.make(phase: .live(host: "10.0.0.233"), last: sample, age: 0.4)
        #expect(h.isLive)
        #expect(h.online == 3)
        #expect(h.total == 5)
        #expect(h.problems == 1)
        #expect(h.headline == "3 of 5 online")
        #expect(h.subline.contains("10.0.0.233"))
        #expect(h.subline.contains("1 problem."))
        #expect(h.groups.flatMap(\.rows) == sample.rows)
        #expect(h.map == .up)
    }

    @Test func nothingStaysGreenOnceAnswersStop() {
        // Both sides of the line, so neither half can pass alone.
        let just = HomeState.make(phase: .live(host: "h"), last: sample, age: HomeState.freshSeconds)
        #expect(just.isLive)
        let late = HomeState.make(phase: .live(host: "h"), last: sample, age: HomeState.freshSeconds + 0.1)
        #expect(!late.isLive)
        #expect(late.online == 0)
        #expect(late.groups.flatMap(\.rows).allSatisfy { $0.state == .unknown })
        #expect(late.headline == "Lost touch with the Jetson")
        // It does not know the doors are shut either, so they may still be tried.
        #expect(late.map == .unknown)
        // It keeps what it last heard, and says how old that is.
        #expect(late.groups[0].rows[0].detail.contains("Last heard 3 s ago: Online"))
    }

    @Test func staleRowsStayStaleEvenIfTheSearchHasMovedOn() {
        for phase: Phase in [.searching, .unreachable, .noService(host: "h", mapOpen: true, twinOpen: false)] {
            let h = HomeState.make(phase: phase, last: sample, age: 1.0)
            #expect(h.groups.flatMap(\.rows).allSatisfy { $0.state == .unknown }, "\(phase)")
            #expect(!h.isLive)
        }
    }

    @Test func beforeAnyAnswerThePartsAskedAboutAreListedAsUnknown() {
        let h = HomeState.make(phase: .searching, last: nil, age: nil)
        let rows = h.groups.flatMap(\.rows)
        for id in ["lidar", "encoders", "gimbal"] {
            #expect(rows.contains { $0.id == id && $0.state == .unknown }, "\(id)")
        }
        #expect(h.online == 0)
    }

    @Test func aJetsonWithNoStatusServiceIsNotCalledUnreachable() {
        let h = HomeState.make(phase: .noService(host: "h", mapOpen: true, twinOpen: false),
                               last: nil, age: nil)
        #expect(h.headline.contains("status service"))
        #expect(h.subline.contains("systemctl --user start amr-status"))
        #expect(h.map == .up)
        #expect(h.twin == .down)
        #expect(h.host == "h")
    }

    @Test func unreachableShutsBothDoorsAndSaysWhatToCheck() {
        let h = HomeState.make(phase: .unreachable, last: nil, age: nil)
        #expect(h.map == .down)
        #expect(h.twin == .down)
        #expect(h.host == nil)
        #expect(h.subline.contains("powered on"))
        #expect(h.subline.contains("Local Network"))
    }

    @Test func theSimulatorSaysSo() {
        let h = HomeState.make(phase: .live(host: "h"), last: status([row("node", .warn)], simulated: true), age: 0)
        #expect(h.subline.contains("SIMULATOR"))
    }

    @Test func aLockedConsoleIsReported() {
        let h = HomeState.make(phase: .live(host: "h"), last: status([], locked: true), age: 0)
        #expect(h.mapLocked)
    }

    @Test func groupsKeepTheOrderTheyAreSent() {
        let names = HomeState.grouped([row("a", .on, group: "Second"), row("b", .on, group: "First"),
                                       row("c", .on, group: "Second")]).map(\.name)
        #expect(names == ["Second", "First"])
    }

    @Test func theTailscaleRangeHasTwoEnds() {
        #expect(HomeState.pathName("100.91.139.105") == "over Tailscale")
        #expect(HomeState.pathName("100.64.0.1") == "over Tailscale")
        #expect(HomeState.pathName("100.127.255.254") == "over Tailscale")
        #expect(HomeState.pathName("100.63.0.1") == "on the local network")
        #expect(HomeState.pathName("100.128.0.1") == "on the local network")
        #expect(HomeState.pathName("10.0.0.233") == "on the local network")
    }
}

@Suite("Start and stop")
struct RunCardTests {
    private func card(_ info: RunInfo?, simulated: Bool = false, age: TimeInterval = 0.2) -> RunCard {
        HomeState.make(phase: .live(host: "h"), last: status([], simulated: simulated, run: info), age: age).run
    }

    @Test func eachStateMapsToItsButtons() {
        #expect(card(run("stopped")) == .stopped(message: nil))
        #expect(card(run("starting")) == .busy("Starting the AMR software"))
        #expect(card(run("stopping")) == .busy("Stopping the AMR software"))
        #expect(card(run("running", armed: true)) == .running(armed: true, simulated: false, message: nil))
        #expect(card(run("running", armed: false)) == .running(armed: false, simulated: false, message: nil))
    }

    @Test func noButtonsOnAnythingButAFreshAnswer() {
        // Pressing Stop on what the Jetson said a minute ago could stop the wrong run.
        #expect(card(run("running", armed: true), age: HomeState.freshSeconds + 0.1) == .hidden)
        let info = status([], run: run("running", armed: true))
        for phase: Phase in [.searching, .unreachable, .noService(host: "h", mapOpen: true, twinOpen: true)] {
            #expect(HomeState.make(phase: phase, last: info, age: 0.2).run == .hidden, "\(phase)")
        }
    }

    @Test func noButtonsWhenTheJetsonOffersNone() {
        #expect(card(run("stopped", control: false)) == .hidden)
        #expect(card(nil) == .hidden)
        #expect(card(run("something-new")) == .hidden)
    }

    @Test func anAnswerWithNoRunBlockStillDecodes() throws {
        let old = #"{"rows":[],"links":{"map":{"port":8080,"up":true},"twin":{"port":8090,"up":true}}}"#
        let s = try JSONDecoder().decode(AMRStatus.self, from: Data(old.utf8))
        #expect(s.run == nil)
    }

    @Test func theJetsonsReasonIsCarried() {
        #expect(card(run("stopped", message: "FAILED: no board")) == .stopped(message: "FAILED: no board"))
    }
}

@Suite("Page addresses")
struct PagesTests {
    private let home = HomeState.make(phase: .live(host: "10.0.0.233"), last: sample, age: 0)

    private func query(_ url: URL?) -> [String: String] {
        let items = url.flatMap { URLComponents(url: $0, resolvingAgainstBaseURL: false)?.queryItems } ?? []
        return Dictionary(uniqueKeysWithValues: items.map { ($0.name, $0.value ?? "") })
    }

    @Test func theMapIsOnTheConsolePort() {
        let u = Pages.url(.map, host: "10.0.0.233", home: home, chosen: .room, token: "")
        #expect(u?.host == "10.0.0.233")
        #expect(u?.port == 8080)
        #expect(u?.path == "/")
        #expect(query(u)["token"] == nil)
        #expect(query(u)["megatron_twin"] == "room")
    }

    @Test func eachTwinIsOnItsOwnPath() {
        for (twin, path) in [(Twin.warehouse, "/twin/"), (.weld, "/weld/"), (.room, "/room/")] {
            let u = Pages.url(.twin(twin), host: "h", home: home, chosen: twin, token: "secret")
            #expect(u?.port == 8090)
            // Through URLComponents, because URL.path drops the trailing slash the
            // real address has, and the twin server's pages depend on it.
            #expect(u.flatMap { URLComponents(url: $0, resolvingAgainstBaseURL: false)?.path } == path)
            // The token is the console's and is not handed to the twin server.
            #expect(query(u)["token"] == nil)
        }
    }

    @Test func aTokenWithOddCharactersSurvives() {
        let u = Pages.url(.map, host: "h", home: home, chosen: .room, token: "a b&c=d")
        #expect(query(u)["token"] == "a b&c=d")
    }

    @Test func theDoorsAreTheTwinServersRootAndNothingElse() {
        func doors(_ s: String) -> Bool { Pages.isDoors(URL(string: s)!, twinPort: 8090) }
        #expect(doors("http://h:8090/"))
        #expect(doors("http://h:8090"))
        #expect(doors("http://h:8090/?megatron_mode=night&shutter=1"))
        #expect(doors("http://h:8090/home/"))
        // The twins themselves, and the map, must open normally.
        #expect(!doors("http://h:8090/room/"))
        #expect(!doors("http://h:8090/twin/"))
        #expect(!doors("http://h:8080/"))
    }
}

@Suite("Settings")
struct PrefsTests {
    @Test func whateverGetsPastedBecomesAddresses() {
        #expect(Prefs.parseHosts("10.0.0.233, 100.91.139.105") == ["10.0.0.233", "100.91.139.105"])
        #expect(Prefs.parseHosts("http://10.0.0.233:8080/\n100.91.139.105") == ["10.0.0.233", "100.91.139.105"])
        #expect(Prefs.parseHosts("  a  a  ") == ["a"])
        #expect(Prefs.parseHosts(" , ") == [])
    }
}
