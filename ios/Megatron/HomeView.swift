import SwiftUI

/// The home screen: what is online and what is not, then the way into the frontend.
/// Every row comes from the Jetson; this file only draws them.
struct HomeView: View {
    let store: StatusStore

    @Environment(\.scenePhase) private var scenePhase
    @AppStorage("twin") private var twinID = Twin.room.rawValue
    @State private var webOpen = false
    @State private var showSettings = false

    private var chosen: Twin { Twin(rawValue: twinID) ?? .room }
    private var polling: Bool { scenePhase == .active && !webOpen }

    var body: some View {
        let home = store.home
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                HomeHeader(home: home) { showSettings = true }
                RunCardView(card: home.run, sending: store.sending, error: store.runError,
                            start: { armed in Task { await store.startSoftware(armed: armed) } },
                            stop: { Task { await store.stopSoftware() } })
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 340), spacing: 16, alignment: .top)],
                          alignment: .leading, spacing: 16) {
                    ForEach(home.groups) { GroupCard(group: $0) }
                }
            }
            .padding(.horizontal, 16)
            .padding(.top, 8)
            .padding(.bottom, 12)
            .frame(maxWidth: 1000)
            .frame(maxWidth: .infinity)
        }
        .background(Theme.bg.ignoresSafeArea())
        .safeAreaInset(edge: .bottom) {
            DoorBar(home: home, chosen: chosen, choose: { twinID = $0.rawValue }, open: open)
        }
        .sheet(isPresented: $showSettings, onDismiss: store.restart) { SettingsView() }
        .task(id: polling) {
            guard polling else { return }
            await store.run()
        }
    }

    private func open(_ page: Page) {
        let home = store.home
        guard let host = home.host,
              let url = Pages.url(page, host: host, home: home, chosen: chosen, token: Prefs.token)
        else { return }
        webOpen = true
        WebPresenter.present(url: url, twinPort: home.twinPort) { webOpen = false }
    }
}

private struct HomeHeader: View {
    let home: HomeState
    let settings: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                BrandMark()
                Text("MEGATRON")
                    .mg(12, 600, mono: true)
                    .tracking(1.4)
                    .foregroundStyle(Theme.inkFaint)
                Spacer()
                Button(action: settings) {
                    Image(systemName: "gearshape")
                        .font(.system(size: 17))
                        .foregroundStyle(Theme.inkDim)
                        .frame(width: 44, height: 44)
                }
                .accessibilityLabel("Settings")
                .accessibilityIdentifier("settings")
            }
            Text(home.headline)
                .mg(30, 700)
                .foregroundStyle(Theme.ink)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("headline")
            Text(home.subline)
                .mg(14)
                .foregroundStyle(Theme.inkDim)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("subline")
            GlanceStrip(rows: home.groups.flatMap(\.rows))
                .padding(.top, 4)
        }
    }
}

/// Start and stop for the AMR software. Stop asks nothing, because stopping is what you
/// want done at once. Arming asks first, because it is what makes the AMR able to move.
private struct RunCardView: View {
    let card: RunCard
    let sending: Bool
    let error: String?
    let start: (Bool) -> Void
    let stop: () -> Void

    @State private var confirmArm = false

    var body: some View {
        if card != .hidden {
            VStack(alignment: .leading, spacing: 12) {
                line
                buttons
                if let note {
                    Text(note)
                        .mg(13)
                        .foregroundStyle(Theme.liveBad)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("run-error")
                }
            }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Theme.pane, in: RoundedRectangle(cornerRadius: 14))
            .overlay(RoundedRectangle(cornerRadius: 14).stroke(Theme.stroke, lineWidth: 1))
            // An alert and not a confirmationDialog. iOS 26 draws the dialog as a popover
            // with no Cancel button, one large "Start armed" and a tap anywhere else to
            // back out, and this question wants an explicit answer either way.
            .alert("Arm the motors?", isPresented: $confirmArm) {
                Button("Cancel", role: .cancel) {}
                Button("Start armed", role: .destructive) { start(true) }
            } message: {
                Text("The AMR can move as soon as someone drives it from the map. "
                    + "With no LiDAR, nothing stops it for obstacles, so keep it in sight.")
            }
        }
    }

    /// The Jetson's reason if it refused, or what its last run said on the way out.
    private var note: String? {
        if let error { return error }
        switch card {
        case .stopped(let message), .running(_, _, let message): return message
        default: return nil
        }
    }

    private var line: some View {
        HStack(spacing: 8) {
            if case .busy = card { ProgressView().controlSize(.small) }
            Text(title)
                .mg(15, 600)
                .foregroundStyle(titleColor)
                .accessibilityIdentifier("run-state")
        }
    }

    private var title: String {
        switch card {
        case .hidden: return ""
        case .stopped: return "AMR software is not running"
        case .busy(let what): return what
        case .running(_, true, _): return "The simulator is running"
        case .running(true, _, _): return "Running, MOTORS ARMED"
        case .running(false, _, _): return "Running, motors disabled"
        case .running(nil, _, _): return "Running"
        }
    }

    private var titleColor: Color {
        if case .running(true, false, _) = card { return Theme.liveWarn }
        return Theme.ink
    }

    @ViewBuilder
    private var buttons: some View {
        switch card {
        case .stopped:
            HStack(spacing: 10) {
                runButton("Start", fill: Theme.plateAmr, id: "run-start") { start(false) }
                runButton("Start armed", fill: nil, id: "run-arm") { confirmArm = true }
            }
        case .running:
            runButton("Stop", fill: Theme.liveBad, id: "run-stop", action: stop)
        case .busy, .hidden:
            EmptyView()
        }
    }

    private func runButton(_ title: String, fill: Color?, id: String,
                           action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title)
                .mg(15, 700)
                .foregroundStyle(fill == nil ? Theme.ink : Color.white)
                .frame(maxWidth: .infinity, minHeight: 44)
                .background(fill ?? Color.clear, in: RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10)
                    .stroke(fill == nil ? Theme.strokeHi : Color.clear, lineWidth: 1))
        }
        .buttonStyle(.plain)
        .disabled(sending)
        .opacity(sending ? 0.6 : 1)
        .accessibilityIdentifier(id)
    }
}

/// One dot per part, so the whole AMR reads at a glance before any word does.
private struct GlanceStrip: View {
    let rows: [StatusRow]

    var body: some View {
        HStack(spacing: 5) {
            ForEach(rows) { row in
                Capsule()
                    .fill(row.state == .on || row.state == .warn || row.state == .fault
                          ? Theme.color(for: row.state) : Theme.strokeHi)
                    .frame(height: 5)
            }
        }
        .accessibilityHidden(true)
    }
}

private struct GroupCard: View {
    let group: HomeState.Group

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(group.name.uppercased())
                .mg(11, 600, mono: true)
                .tracking(1.2)
                .foregroundStyle(Theme.inkFaint)
                .padding(.leading, 4)
            VStack(spacing: 0) {
                ForEach(Array(group.rows.enumerated()), id: \.element.id) { i, row in
                    if i > 0 {
                        Rectangle().fill(Theme.stroke).frame(height: 1).padding(.leading, 34)
                    }
                    RowView(row: row)
                }
            }
            .background(Theme.pane, in: RoundedRectangle(cornerRadius: 14))
            .overlay(RoundedRectangle(cornerRadius: 14).stroke(Theme.stroke, lineWidth: 1))
        }
    }
}

private struct RowView: View {
    let row: StatusRow

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            StateDot(state: row.state)
            VStack(alignment: .leading, spacing: 3) {
                Text(row.name)
                    .mg(16, 600)
                    .foregroundStyle(Theme.ink)
                Text(row.detail)
                    .mg(13)
                    .foregroundStyle(Theme.inkFaint)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            Text(row.state.word)
                .mg(11, 600, mono: true)
                .foregroundStyle(row.state == .off || row.state == .unknown
                                 ? Theme.inkFaint : Theme.color(for: row.state))
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(Theme.color(for: row.state).opacity(0.13), in: Capsule())
                .fixedSize()
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 11)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(row.name), \(row.state.word). \(row.detail)")
        .accessibilityIdentifier("row-\(row.id)")
    }
}

/// A filled dot means there is evidence the part is up. Off and unknown are both
/// grey, and differ in shape, so "not there" and "could not check" do not look alike
/// to someone who reads the screen by colour alone.
private struct StateDot: View {
    let state: RowState

    var body: some View {
        Group {
            switch state {
            case .on, .warn, .fault:
                Circle().fill(Theme.color(for: state))
            case .off:
                Circle().stroke(Theme.liveIdle, lineWidth: 1.5)
            case .unknown:
                Circle().stroke(Theme.liveIdle, style: StrokeStyle(lineWidth: 1.5, dash: [2, 2]))
            }
        }
        .frame(width: 9, height: 9)
        .frame(width: 10)
    }
}

/// The two doors, as on the doors page: the AMR map, and the chosen twin.
private struct DoorBar: View {
    let home: HomeState
    let chosen: Twin
    let choose: (Twin) -> Void
    let open: (Page) -> Void

    var body: some View {
        HStack(spacing: 12) {
            DoorButton(number: "01", title: "AMR map", state: home.map, locked: home.mapLocked,
                       plate: Theme.plateAmr, identifier: "open-map") { open(.map) }
            DoorButton(number: "02", title: chosen.label, state: home.twin, locked: false,
                       plate: Theme.plateTwin, identifier: "open-twin") { open(.twin(chosen)) }
                .overlay(alignment: .topTrailing) {
                    Menu {
                        ForEach(Twin.allCases) { twin in
                            Button {
                                choose(twin)
                            } label: {
                                if twin == chosen {
                                    Label(twin.label, systemImage: "checkmark")
                                } else {
                                    Text(twin.label)
                                }
                            }
                        }
                    } label: {
                        Image(systemName: "chevron.up.chevron.down")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(Theme.inkDim)
                            .frame(width: 44, height: 44)
                    }
                    .accessibilityLabel("Choose a twin")
                    .accessibilityIdentifier("choose-twin")
                }
        }
        .padding(.horizontal, 16)
        .padding(.top, 10)
        .padding(.bottom, 8)
        .frame(maxWidth: 1000)
        .frame(maxWidth: .infinity)
        .background(Theme.bg)
        .overlay(alignment: .top) { Rectangle().fill(Theme.stroke).frame(height: 1) }
    }
}

private struct DoorButton: View {
    let number: String
    let title: String
    let state: PortState
    let locked: Bool
    let plate: Color
    let identifier: String
    let action: () -> Void

    private var caption: String {
        if locked { return "Needs its token" }
        switch state {
        case .up: return "Open"
        case .down: return "Not running"
        case .unknown: return "Not known"
        }
    }

    var body: some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: 6) {
                Text(number)
                    .mg(11, 600, mono: true)
                    .foregroundStyle(Theme.inkFaint)
                Text(title)
                    .mg(17, 700)
                    .foregroundStyle(Theme.ink)
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
                HStack(spacing: 6) {
                    Circle()
                        .fill(state == .up ? plate : Theme.strokeHi)
                        .frame(width: 7, height: 7)
                    Text(caption)
                        .mg(12)
                        .foregroundStyle(Theme.inkFaint)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(14)
            .background(Theme.pane, in: RoundedRectangle(cornerRadius: 14))
            .overlay(alignment: .bottom) {
                // The door's plate: coloured when there is something behind it.
                RoundedRectangle(cornerRadius: 2)
                    .fill(state == .up ? plate : Theme.strokeHi)
                    .frame(height: 3)
                    .padding(.horizontal, 14)
            }
            .overlay(RoundedRectangle(cornerRadius: 14).stroke(Theme.stroke, lineWidth: 1))
        }
        .buttonStyle(.plain)
        // Disabled only when it is KNOWN to be down. "Not known" still gets to try.
        .disabled(state == .down)
        .opacity(state == .down ? 0.6 : 1)
        .accessibilityLabel("\(title), \(caption)")
        .accessibilityIdentifier(identifier)
    }
}
