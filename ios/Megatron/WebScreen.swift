import SafariServices
import SwiftUI
import UIKit
import WebKit

/// The real frontend, loaded live from the Jetson. Nothing of web/ is bundled in
/// this app, so a change there reaches the phone the next time a page opens.
///
/// A UIKit controller and not a SwiftUI sheet, for one reason: the page's bar is dark
/// in both modes, and only a controller presented full screen can turn the status bar
/// light over it. A SwiftUI cover follows the phone's mode, which is black text on a
/// dark bar by day.
final class WebHostController: UIViewController, WKNavigationDelegate, WKUIDelegate {
    private let url: URL
    private let twinPort: Int
    private let onClose: () -> Void
    private var webView: WKWebView?
    private var failure: UIViewController?

    init(url: URL, twinPort: Int, onClose: @escaping () -> Void) {
        self.url = url
        self.twinPort = twinPort
        self.onClose = onClose
        super.init(nibName: nil, bundle: nil)
        modalPresentationStyle = .fullScreen
        modalTransitionStyle = .crossDissolve
        modalPresentationCapturesStatusBarAppearance = true
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("not from a storyboard") }

    override var preferredStatusBarStyle: UIStatusBarStyle { .lightContent }

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = Theme.barUIColor

        let config = WKWebViewConfiguration()
        // The default store persists, so the page's own memory survives between
        // opens: which twin, and the moon button's choice.
        config.websiteDataStore = .default()
        let web = WKWebView(frame: .zero, configuration: config)
        web.navigationDelegate = self
        web.uiDelegate = self
        web.isOpaque = false
        web.backgroundColor = Theme.barUIColor
        web.allowsLinkPreview = false
        web.scrollView.bounces = false
        // The pages lay themselves out with viewport-fit=cover and read the bottom
        // inset themselves (--safe-b). Their bar has no top inset, which is why the
        // web view stops at the safe area on top and not at the bottom.
        web.scrollView.contentInsetAdjustmentBehavior = .never
        #if DEBUG
        web.isInspectable = true
        #endif

        web.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(web)
        let safe = view.safeAreaLayoutGuide
        NSLayoutConstraint.activate([
            web.topAnchor.constraint(equalTo: safe.topAnchor),
            web.leadingAnchor.constraint(equalTo: safe.leadingAnchor),
            web.trailingAnchor.constraint(equalTo: safe.trailingAnchor),
            web.bottomAnchor.constraint(equalTo: view.bottomAnchor),
        ])
        webView = web
        load()
    }

    /// Hand driving must not lock the screen mid-drive. If the phone is locked or the
    /// app leaves the foreground anyway, the page's heartbeat stops and the robot's
    /// own MANUAL_HEARTBEAT_S stops the wheels, which is the design (tank_api.py).
    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        UIApplication.shared.isIdleTimerDisabled = true
    }

    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        UIApplication.shared.isIdleTimerDisabled = false
    }

    private func load() {
        clearFailure()
        // Never the disk's copy of the page itself. The servers send no-cache for
        // everything else, so the files it pulls in are revalidated too.
        webView?.load(URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData,
                                 timeoutInterval: 6))
    }

    private func close() {
        // Stop the page now rather than when it is deallocated, so its streams to
        // the robot end with the screen.
        webView?.stopLoading()
        webView?.loadHTMLString("", baseURL: nil)
        dismiss(animated: true) { [onClose] in onClose() }
    }

    // MARK: Navigation

    func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction,
                 decisionHandler: @escaping @MainActor @Sendable (WKNavigationActionPolicy) -> Void) {
        if navigationAction.targetFrame?.isMainFrame == true,
           let target = navigationAction.request.url,
           Pages.isDoors(target, twinPort: twinPort) {
            decisionHandler(.cancel)
            close()
            return
        }
        decisionHandler(.allow)
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation?) {
        clearFailure()
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation?, withError error: any Error) {
        show(error)
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation?,
                 withError error: any Error) {
        show(error)
    }

    /// iOS can kill a page's process under memory pressure and leave a blank white
    /// view with no error. Reload, which reconnects it to the robot.
    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        webView.reload()
    }

    // MARK: What a browser does that a bare web view does not

    /// A new tab (the printable QR sheets). They have no bar and no way back, so they
    /// open in a Safari sheet, which has its own Done button.
    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration,
                 for navigationAction: WKNavigationAction,
                 windowFeatures: WKWindowFeatures) -> WKWebView? {
        if let target = navigationAction.request.url, ["http", "https"].contains(target.scheme) {
            present(SFSafariViewController(url: target), animated: true)
        }
        return nil
    }

    /// Without these, confirm() silently answers no: "Forget everything the AMR has
    /// mapped?" in web/app.js would look like a button that does nothing.
    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping @MainActor @Sendable (Bool) -> Void) {
        let alert = UIAlertController(title: nil, message: message, preferredStyle: .alert)
        alert.addAction(UIAlertAction(title: "Cancel", style: .cancel) { _ in completionHandler(false) })
        alert.addAction(UIAlertAction(title: "OK", style: .default) { _ in completionHandler(true) })
        present(alert, animated: true)
    }

    func webView(_ webView: WKWebView, runJavaScriptAlertPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping @MainActor @Sendable () -> Void) {
        let alert = UIAlertController(title: nil, message: message, preferredStyle: .alert)
        alert.addAction(UIAlertAction(title: "OK", style: .default) { _ in completionHandler() })
        present(alert, animated: true)
    }

    // MARK: When a page will not load

    private func show(_ error: any Error) {
        let e = error as NSError
        // Cancelled is a navigation being replaced by another, or this screen closing.
        if e.domain == NSURLErrorDomain, e.code == NSURLErrorCancelled { return }
        // WebKit's "frame load interrupted", which the doors decision above causes.
        if e.domain == "WebKitErrorDomain", e.code == 102 { return }
        clearFailure()
        let screen = UIHostingController(rootView: LoadFailView(
            message: e.localizedDescription,
            retry: { [weak self] in self?.load() },
            home: { [weak self] in self?.close() }))
        screen.view.backgroundColor = .clear
        addChild(screen)
        screen.view.frame = view.bounds
        screen.view.autoresizingMask = [.flexibleWidth, .flexibleHeight]
        view.addSubview(screen.view)
        screen.didMove(toParent: self)
        failure = screen
    }

    private func clearFailure() {
        guard let screen = failure else { return }
        screen.willMove(toParent: nil)
        screen.view.removeFromSuperview()
        screen.removeFromParent()
        failure = nil
    }
}

private struct LoadFailView: View {
    let message: String
    let retry: () -> Void
    let home: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("This page would not open")
                .mg(24, 700)
                .foregroundStyle(Theme.ink)
            Text(message)
                .mg(14)
                .foregroundStyle(Theme.inkDim)
            HStack(spacing: 12) {
                Button("Try again", action: retry)
                    .buttonStyle(.borderedProminent)
                    .tint(Theme.plateAmr)
                    .accessibilityIdentifier("web-retry")
                Button("Home", action: home)
                    .buttonStyle(.bordered)
                    .accessibilityIdentifier("web-home")
            }
            .padding(.top, 4)
        }
        .padding(24)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
        .background(Theme.bg)
    }
}

enum WebPresenter {
    @MainActor
    static func present(url: URL, twinPort: Int, onClose: @escaping () -> Void) {
        let scene = UIApplication.shared.connectedScenes
            .compactMap { $0 as? UIWindowScene }
            .first { $0.activationState == .foregroundActive }
        guard var top = scene?.keyWindow?.rootViewController else {
            onClose()
            return
        }
        while let next = top.presentedViewController { top = next }
        top.present(WebHostController(url: url, twinPort: twinPort, onClose: onClose), animated: true)
    }
}
