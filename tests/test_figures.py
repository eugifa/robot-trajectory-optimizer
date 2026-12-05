import unittest
from xml.etree import ElementTree

import numpy as np

from robot_trajectory_optimizer.simulator.viewer.figures import telemetry_signals, telemetry_svg
from robot_trajectory_optimizer.robot.differential_drive import TRACK_WIDTH, WHEEL_RADIUS


class TelemetryTests(unittest.TestCase):
    def test_signed_signals_and_wheel_acceleration_over_unequal_intervals(self):
        states = [
            [0, 1, 0, 0, 0],
            [1, 1, 0, -4, -8],
            [1, 3, 0, -8, -4],
        ]
        speed, yaw, acceleration, distance = telemetry_signals(states, [0, 0.5, 2], (3, 1))

        np.testing.assert_allclose(speed, WHEEL_RADIUS * np.array([0, -6, -6]))
        np.testing.assert_allclose(yaw, WHEEL_RADIUS / TRACK_WIDTH * np.array([0, 4, -4]))
        np.testing.assert_allclose(acceleration, [[-16, -8], [8 / 3, -8 / 3]])
        np.testing.assert_allclose(distance, [3, 2, np.sqrt(8)])

    def test_svg_exposes_each_signal_and_its_playback_cursor(self):
        states = [[0, 0, 0, 0, 0], [1, 0, 0, 2, 1]]
        markup = telemetry_svg(states, [0, 1], (2, 0))
        self.assertTrue(markup.startswith("<svg "))
        root = ElementTree.fromstring(markup)
        left, right = float(root.attrib["data-x0"]), float(root.attrib["data-x1"])
        width = float(root.attrib["viewBox"].split()[2])
        self.assertTrue(0 < left < right < width)
        for index in range(4):
            signal = root.find(f".//*[@id='signal-{index}']")
            path = signal.find(f".//*[@id='cursor-{index}']/*")
            readout = signal.find(f".//*[@id='readout-{index}']/*")
            _, x0, _, _, x1, _ = path.attrib["d"].split()
            self.assertAlmostEqual(float(x0), left, places=4)
            self.assertAlmostEqual(float(x1), left, places=4)
            self.assertEqual(readout.tag, "{http://www.w3.org/2000/svg}text")
