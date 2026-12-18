import unittest

from clarification_eval import summarize


def row(arm, route, asked=False, gold=None):
    return {"case":"case1","arm":arm,"gold":["payments"] if gold is None else gold,
            "asked":asked,"route":route}


class ClarificationEvaluationTests(unittest.TestCase):
    def test_gates_pass_on_correct_resolution_without_extra_question(self):
        result = summarize([row("static",None,True),row("adaptive","payments",True)])
        self.assertTrue(result["point_estimate_meets_all_gates"])
        self.assertEqual(result["relative_unresolved_reduction"],1)

    def test_guessing_does_not_count_as_improvement(self):
        result = summarize([row("static",None,gold=[]),row("adaptive","payments",gold=[])])
        self.assertFalse(result["point_estimate_meets_all_gates"])
        self.assertEqual(result["counts"]["adaptive"]["wrong"],1)

    def test_abstention_and_unresolved_with_supported_route_are_separate(self):
        rows = [row("static", None, gold=[]), row("adaptive", None, gold=[])]
        rows += [dict(row(arm, None), case="case2") for arm in ("static", "adaptive")]
        counts = summarize(rows)["counts"]["adaptive"]
        self.assertEqual(counts["unresolved"], 2)
        self.assertEqual(counts["correct_abstentions"], 1)
        self.assertEqual(counts["unresolved_with_supported_route"], 1)
        self.assertEqual(counts["correct"], 1)
        self.assertEqual(counts["wrong"], 0)

    def test_incomplete_or_inconsistent_pairs_fail(self):
        for rows in [[row("static",None)],
                     [row("static",None),row("adaptive",None,gold=[])],
                     [row("static",None),row("static",None)]]:
            with self.assertRaises(ValueError):
                summarize(rows)
