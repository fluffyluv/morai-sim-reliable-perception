import unittest

from morai_reliable.validation.engine import Criteria, Evaluator, TelemetrySample, evaluate_stream


def sample(t, x=0, speed=2, collision_ids=()):
    return TelemetrySample(t, x, 0, speed, collision_ids)


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.criteria = Criteria(goal_x=10, goal_y=0, goal_radius_m=0.5)

    def test_departure_not_preparation_starts_drive_clock(self):
        samples = [sample(t, speed=0) for t in range(20)]
        samples += [sample(20, speed=2), sample(21, 10, 0), sample(22, 10, 0)]
        result = evaluate_stream(samples, self.criteria)
        self.assertEqual(result.verdict, "SUCCESS")
        self.assertEqual(result.elapsed_s, 2)
        self.assertEqual(result.observed_s, 22)

    def test_twenty_seconds_is_continuous_not_accumulated(self):
        samples = [sample(0)]
        samples += [sample(t, 1, 0) for t in range(1, 16)]
        samples += [sample(16, 2, 2)]
        samples += [sample(t, 3, 0) for t in range(17, 37)]
        result = evaluate_stream(samples, self.criteria)
        self.assertEqual(result.verdict, "INCOMPLETE_REPLAY")
        samples.append(sample(37, 3, 0))
        self.assertEqual(evaluate_stream(samples, self.criteria).verdict, "STANDSTILL")

    def test_exactly_one_kph_is_stopped(self):
        c = Criteria(goal_x=100, goal_y=0, continuous_stop_s=2)
        result = evaluate_stream([sample(0), sample(1, 1, 1/3.6), sample(2, 1, 1/3.6), sample(3, 1, 1/3.6)], c)
        self.assertEqual(result.verdict, "STANDSTILL")

    def test_goal_requires_hold_and_restarts_outside_radius(self):
        result = evaluate_stream([sample(0), sample(1, 10, 0), sample(1.5, 9, 0),
                                  sample(2, 10, 0), sample(3, 10, 0)], self.criteria)
        self.assertEqual(result.verdict, "SUCCESS")
        self.assertEqual(result.elapsed_s, 3)

    def test_pass_through_goal_has_no_speed_limit(self):
        c = Criteria(goal_x=10, goal_y=0, goal_speed_max_mps=None, goal_hold_s=0)
        self.assertEqual(evaluate_stream([sample(0), sample(1, 10, 5)], c).verdict, "SUCCESS")

    def test_collision_wins_over_goal(self):
        result = evaluate_stream([sample(0), sample(1, 10, 0, ("box",))], self.criteria)
        self.assertEqual(result.verdict, "COLLISION")
        self.assertEqual(result.collision_ids, ("box",))

    def test_collision_during_preparation_not_silently_ignored(self):
        result = evaluate_stream([sample(0, speed=0, collision_ids=("box",))], self.criteria)
        self.assertEqual(result.verdict, "COLLISION")
        self.assertFalse(result.departed)

    def test_sample_gap_is_not_twenty_seconds_of_stationary_evidence(self):
        result = evaluate_stream([sample(0), sample(1, 1, 0), sample(25, 1, 0)], self.criteria)
        self.assertEqual(result.verdict, "TELEMETRY_LOSS")
        self.assertEqual(result.category, "SYSTEM_ERROR")

    def test_drive_deadline_starts_at_departure_and_goal_at_boundary_is_valid(self):
        c = Criteria(goal_x=10, goal_y=0, drive_timeout_s=3, goal_hold_s=0)
        self.assertEqual(evaluate_stream([sample(0), sample(1), sample(2), sample(3, 10, 0)], c).verdict, "SUCCESS")
        self.assertEqual(evaluate_stream([sample(0), sample(1), sample(2), sample(3)], c).verdict, "TIMEOUT")

    def test_no_departure(self):
        result = evaluate_stream([sample(t, speed=0) for t in range(31)], self.criteria)
        self.assertEqual(result.verdict, "NO_DEPARTURE")
        self.assertEqual(result.elapsed_s, 0)

    def test_empty_or_short_recording_is_not_a_success(self):
        self.assertEqual(evaluate_stream([], self.criteria).verdict, "INCOMPLETE_REPLAY")

    def test_bad_numbers_and_clock_reversal_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_stream([sample(0), sample(0)], self.criteria)
        with self.assertRaises(ValueError):
            evaluate_stream([sample(float("nan"))], self.criteria)
        with self.assertRaises(ValueError):
            Criteria(goal_x=10, goal_y=0, drive_timeout_s=0)
        with self.assertRaises(ValueError):
            Criteria(goal_x=True, goal_y=0)
        with self.assertRaises(ValueError):
            TelemetrySample.from_dict({"time_s":0, "x":0, "y":0, "speed_mps":False})

    def test_terminal_result_is_sticky(self):
        engine = Evaluator(self.criteria)
        first = engine.feed(sample(0, collision_ids=("box",)))
        self.assertIs(engine.feed(sample(1, 10, 0)), first)

    def test_spawn_at_goal_without_departure_is_not_success(self):
        result = evaluate_stream([sample(t, 10, 0) for t in range(31)], self.criteria)
        self.assertEqual(result.verdict, "NO_DEPARTURE")

    def test_late_collision_on_final_goal_frame_is_not_success(self):
        result = evaluate_stream([sample(0), sample(1, 10, 0), sample(2, 10, 0, ("pedestrian",))], self.criteria)
        self.assertEqual(result.verdict, "COLLISION")

    def test_goal_after_deadline_cannot_pass(self):
        c = Criteria(goal_x=10, goal_y=0, drive_timeout_s=2, goal_hold_s=1)
        self.assertEqual(evaluate_stream([sample(0), sample(1), sample(2, 10, 0), sample(3, 10, 0)], c).verdict, "TIMEOUT")


if __name__ == "__main__":
    unittest.main()
