import SwiftUI

// The Megatron app. CLAUDE.md section 42 is the record.
//
// TWO HALVES ON PURPOSE. The home screen is native, and it only draws the rows
// amr_status.py sends. Everything after it (the AMR map, the 3-D map, the twins)
// is the real frontend, loaded live from the Jetson in a web view, so a change to
// web/ reaches this app the next time a page opens, with nothing rebuilt here.
@main
struct MegatronApp: App {
    @State private var store = StatusStore()

    var body: some Scene {
        WindowGroup {
            HomeView(store: store)
        }
    }
}
