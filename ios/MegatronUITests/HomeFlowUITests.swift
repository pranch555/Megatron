import XCTest

/// The whole walk, in the real app against real servers: home screen, into the AMR
/// map, and back. It needs amr_status.py, sim_server.py and twin_server.py running on
/// this Mac (the simulator shares the Mac's loopback), or on the machine named by
/// TEST_RUNNER_MEGATRON_TEST_HOST. It skips, loudly, without them. It only opens
/// pages and comes back, and sends the robot nothing.
final class HomeFlowUITests: XCTestCase {
    private var host: String {
        ProcessInfo.processInfo.environment["MEGATRON_TEST_HOST"] ?? "127.0.0.1"
    }

    private func launch() -> XCUIApplication {
        let app = XCUIApplication()
        app.launchArguments = ["-hosts", host]
        app.launch()
        return app
    }

    private func keep(_ name: String) {
        let shot = XCTAttachment(screenshot: XCUIScreen.main.screenshot())
        shot.name = name
        shot.lifetime = .keepAlways
        add(shot)
    }

    private func serversAreUp() -> Bool {
        let s = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var up = false
        let url = URL(string: "http://\(host):8091/api/status")!
        URLSession.shared.dataTask(with: url) { _, r, _ in
            up = (r as? HTTPURLResponse)?.statusCode == 200
            s.signal()
        }.resume()
        _ = s.wait(timeout: .now() + 3)
        return up
    }

    /// Presses Start, Start armed and Stop for real, so it may only ever run against this
    /// Mac: amr_status.py with --run-script standing in a simulator for run_tank.sh. It
    /// refuses any other address, and needs MEGATRON_TEST_RUN=1 on top of that, so no
    /// ordinary test run and no real robot can be started by it.
    @MainActor
    func testStartAndStopOnThisMacOnly() throws {
        try XCTSkipUnless(host == "127.0.0.1", "this test never presses Start on a real robot")
        try XCTSkipUnless(ProcessInfo.processInfo.environment["MEGATRON_TEST_RUN"] == "1",
                          "needs amr_status.py --run-script, see CLAUDE.md 42.7")
        try XCTSkipUnless(serversAreUp(), "amr_status.py is not answering on \(host)")
        let app = launch()
        let startButton = app.buttons["run-start"]
        XCTAssertTrue(startButton.waitForExistence(timeout: 15), "no Start button")
        keep("run-stopped")

        // Arming asks first, and Cancel means nothing happens.
        app.buttons["run-arm"].tap()
        let cancel = app.alerts.buttons["Cancel"]
        XCTAssertTrue(cancel.waitForExistence(timeout: 5), "arming did not ask first")
        keep("run-confirm")
        cancel.tap()
        sleep(2)
        XCTAssertTrue(startButton.exists, "Cancel started something")

        startButton.tap()
        let stopButton = app.buttons["run-stop"]
        XCTAssertTrue(stopButton.waitForExistence(timeout: 40), "it never came up")
        let open = app.buttons["open-map"]
        let ready = expectation(for: NSPredicate(format: "label CONTAINS 'Open'"), evaluatedWith: open)
        wait(for: [ready], timeout: 15)
        keep("run-running")

        stopButton.tap()
        XCTAssertTrue(startButton.waitForExistence(timeout: 30), "it never stopped")
        keep("run-stopped-again")

        // And the armed path, through its confirmation.
        app.buttons["run-arm"].tap()
        let confirm = app.alerts.buttons["Start armed"]
        XCTAssertTrue(confirm.waitForExistence(timeout: 5), "arming did not ask first")
        confirm.tap()
        XCTAssertTrue(stopButton.waitForExistence(timeout: 40), "the armed start never came up")
        stopButton.tap()
        XCTAssertTrue(startButton.waitForExistence(timeout: 30), "it never stopped")
    }

    @MainActor
    func testHomeShowsTheParts() throws {
        try XCTSkipUnless(serversAreUp(), "amr_status.py is not answering on \(host)")
        let app = launch()
        let lidar = app.descendants(matching: .any)["row-lidar"]
        XCTAssertTrue(lidar.waitForExistence(timeout: 10))
        XCTAssertTrue(app.descendants(matching: .any)["row-encoders"].exists)
        XCTAssertTrue(app.descendants(matching: .any)["row-gimbal"].exists)
        let headline = app.staticTexts["headline"]
        let got = expectation(for: NSPredicate(format: "label CONTAINS ' online'"), evaluatedWith: headline)
        wait(for: [got], timeout: 10)
        keep("home")
    }

    @MainActor
    func testOpensTheMapAndComesBack() throws {
        try XCTSkipUnless(serversAreUp(), "amr_status.py is not answering on \(host)")
        let app = launch()
        let open = app.buttons["open-map"]
        XCTAssertTrue(open.waitForExistence(timeout: 10))
        let enabled = expectation(for: NSPredicate(format: "isEnabled == true"), evaluatedWith: open)
        wait(for: [enabled], timeout: 10)
        let ready = expectation(for: NSPredicate(format: "label CONTAINS 'Open'"), evaluatedWith: open)
        wait(for: [ready], timeout: 10)
        open.tap()

        let web = app.webViews.firstMatch
        XCTAssertTrue(web.waitForExistence(timeout: 10))
        let brand = web.links["Back to the doors"]
        XCTAssertTrue(brand.waitForExistence(timeout: 15), "the map page did not load")
        sleep(3)
        keep("map")

        brand.tap()
        XCTAssertTrue(app.staticTexts["headline"].waitForExistence(timeout: 10),
                      "the Megatron button did not come back to the home screen")
        keep("home-after-map")
    }

    @MainActor
    func testOpensATwinAndComesBack() throws {
        try XCTSkipUnless(serversAreUp(), "amr_status.py is not answering on \(host)")
        let app = launch()
        let open = app.buttons["open-twin"]
        XCTAssertTrue(open.waitForExistence(timeout: 10))
        let ready = expectation(for: NSPredicate(format: "label CONTAINS 'Open'"), evaluatedWith: open)
        wait(for: [ready], timeout: 10)
        open.tap()
        let web = app.webViews.firstMatch
        XCTAssertTrue(web.waitForExistence(timeout: 10))
        let brand = web.links["Back to the doors"]
        XCTAssertTrue(brand.waitForExistence(timeout: 20), "the twin page did not load")
        sleep(4)
        keep("twin")
        brand.tap()
        XCTAssertTrue(app.staticTexts["headline"].waitForExistence(timeout: 10))
    }
}
