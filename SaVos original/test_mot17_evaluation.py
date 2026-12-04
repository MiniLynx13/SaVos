import unittest

from mot17_evaluation import evaluate_window


class EvaluateWindowTest(unittest.TestCase):
    def test_two_missing_boxes_do_not_count_as_retained(self):
        self.assertEqual(evaluate_window([None, None]),
                         {"active": 0, "longest_gap": 2, "retained": False})

    def test_gaps_include_window_boundaries(self):
        box = [0, 0, 10, 10]
        self.assertTrue(evaluate_window([None, None, box, None, None])["retained"])
        self.assertFalse(evaluate_window([box, None, None, None])["retained"])
