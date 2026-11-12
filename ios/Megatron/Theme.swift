import SwiftUI
import UIKit

/// web/theme/theme.css for the one screen that is not a web page: Clean suite by
/// day, Night shift by night, following the phone's dark setting.
///
/// A colour typed twice drifts (CLAUDE.md 12.2), and these have to be typed twice
/// because the app has no CSS engine on its home screen. So each line names its
/// token, and tests/test_amr_status.py compares every pair with theme.css.
enum Theme {
    static let bg = pair("#eef1f5", "#0b131b")        // --bg
    static let pane = pair("#ffffff", "#111c27")      // --pane
    static let stroke = pair("#e2e6ec", "#1e2d3b")    // --stroke
    static let strokeHi = pair("#cfd5dd", "#2c4155")  // --stroke-hi
    static let ink = pair("#17202b", "#dce6ef")       // --ink
    static let inkDim = pair("#3a4553", "#aebdcc")    // --ink-dim
    static let inkFaint = pair("#6b7684", "#8aa0b3")  // --ink-faint
    static let liveOk = pair("#1d9a51", "#3fd0c9")    // --live-ok
    static let liveIdle = pair("#7a8592", "#8aa0b3")  // --live-idle
    static let liveWarn = pair("#c98a00", "#ffb547")  // --live-warn
    static let liveBad = pair("#d9493f", "#ff5a4f")   // --live-bad
    static let plateAmr = pair("#22b35e", "#ffb547")  // --plate-amr
    static let plateTwin = pair("#22b35e", "#3fd0c9") // --plate-twin
    static let bar = pair("#1d2530", "#0e1822")       // --bar

    /// The bar behind the status bar on a web page, as UIKit needs it.
    static var barUIColor: UIColor { dynamic("#1d2530", "#0e1822") }

    static func color(for state: RowState) -> Color {
        switch state {
        case .on: liveOk
        case .warn: liveWarn
        case .fault: liveBad
        case .off, .unknown: liveIdle
        }
    }

    private static func pair(_ day: String, _ night: String) -> Color {
        Color(uiColor: dynamic(day, night))
    }

    private static func dynamic(_ day: String, _ night: String) -> UIColor {
        let d = rgb(day), n = rgb(night)
        return UIColor { $0.userInterfaceStyle == .dark ? n : d }
    }

    private static func rgb(_ hex: String) -> UIColor {
        let v = Int(hex.dropFirst(), radix: 16) ?? 0
        return UIColor(red: CGFloat((v >> 16) & 255) / 255,
                       green: CGFloat((v >> 8) & 255) / 255,
                       blue: CGFloat(v & 255) / 255, alpha: 1)
    }

    /// The bundled fonts are variable, one file each, so the weight is an axis
    /// value (the CSS number) and not a separate font.
    /// 0x77676874 is the OpenType tag "wght".
    static func font(size: CGFloat, weight: CGFloat, mono: Bool, night: Bool) -> Font {
        let name: String
        switch (mono, night) {
        case (false, false): name = "Figtree-Light"            // --sans, day
        case (true, false): name = "SplineSansMono-Regular"    // --mono, day
        case (false, true): name = "Sora-Regular"              // --sans, night
        case (true, true): name = "AzeretMono-Thin"            // --mono, night
        }
        guard let base = UIFont(name: name, size: size) else {
            return .system(size: size, weight: .regular, design: mono ? .monospaced : .default)
        }
        let key = UIFontDescriptor.AttributeName(rawValue: kCTFontVariationAttribute as String)
        let described = base.fontDescriptor.addingAttributes([key: [0x77676874: weight]])
        return Font(UIFontMetrics.default.scaledFont(for: UIFont(descriptor: described, size: size)))
    }
}

private struct MgFont: ViewModifier {
    @Environment(\.colorScheme) private var scheme
    let size: CGFloat
    let weight: CGFloat
    let mono: Bool

    func body(content: Content) -> some View {
        content.font(Theme.font(size: size, weight: weight, mono: mono, night: scheme == .dark))
    }
}

extension View {
    /// The page's type: `mg(15, 600)` is 15 pt at weight 600 in the mode's sans.
    func mg(_ size: CGFloat, _ weight: CGFloat = 400, mono: Bool = false) -> some View {
        modifier(MgFont(size: size, weight: weight, mono: mono))
    }
}

/// The Megatron mark, from web/index.html's brand button (viewBox 0 0 30 22).
struct BrandMark: View {
    var body: some View {
        Canvas { ctx, size in
            let k = min(size.width / 30, size.height / 22)
            func rounded(_ x: CGFloat, _ y: CGFloat, _ w: CGFloat, _ h: CGFloat, _ r: CGFloat,
                         _ opacity: Double) {
                let rect = CGRect(x: x * k, y: y * k, width: w * k, height: h * k)
                ctx.fill(Path(roundedRect: rect, cornerRadius: r * k),
                         with: .color(Theme.ink.opacity(opacity)))
            }
            rounded(1.5, 13, 27, 7, 3.5, 1)
            rounded(5, 6.5, 17, 7.5, 1.6, 0.78)
            rounded(16, 2, 6, 5, 1.2, 1)
        }
        .frame(width: 22, height: 16)
        .accessibilityHidden(true)
    }
}
