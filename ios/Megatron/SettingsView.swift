import SwiftUI

/// Where to find the Jetson. Everything else the app shows comes from the Jetson.
struct SettingsView: View {
    @Environment(\.dismiss) private var dismiss
    @State private var hosts = Prefs.hostsText
    @State private var token = Prefs.token

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("Addresses", text: $hosts, axis: .vertical)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .keyboardType(.numbersAndPunctuation)
                        .accessibilityIdentifier("settings-hosts")
                } header: {
                    Text("Jetson addresses")
                } footer: {
                    Text("Tried in order, separated by commas: its Wi-Fi address first, then its "
                        + "Tailscale address. The Tailscale address does not change.")
                }
                Section {
                    SecureField("None", text: $token)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                } header: {
                    Text("Token")
                } footer: {
                    Text("Only if run_tank.sh or amr_status.py was started with --token.")
                }
                Section {
                    Button("Use the default addresses") {
                        hosts = Prefs.defaultHosts.joined(separator: ", ")
                    }
                }
            }
            .navigationTitle("Settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") {
                        Prefs.hostsText = hosts
                        Prefs.token = token
                        dismiss()
                    }
                    .accessibilityIdentifier("settings-done")
                }
            }
        }
    }
}
