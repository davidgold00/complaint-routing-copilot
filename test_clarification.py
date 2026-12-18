import unittest
from unittest.mock import patch

from clarification import FEE, PAYMENT, PURCHASE, choose_question
from workbench import make_card

TEXT = "I called about an item that showed up incorrectly on my card account."


def ranked(*items):
    return [dict(route=r, model_score=p, model_support_terms=[]) for r, p in items]


class ClarificationTests(unittest.TestCase):
    def test_close_pairs_get_distinct_questions(self):
        self.assertEqual(choose_question(ranked((FEE,.42),(PURCHASE,.39)))["question_id"],
                         "fee-or-charge")
        self.assertEqual(choose_question(ranked((PAYMENT,.42),(PURCHASE,.39)))["question_id"],
                         "payment-or-charge")

    def test_dominant_route_and_diffuse_scores_get_no_prompt(self):
        for items in [((FEE,.8),(PURCHASE,.12)), ((FEE,.22),(PURCHASE,.19))]:
            self.assertEqual(choose_question(ranked(*items))["status"],"not_suggested")

    def test_does_not_ask_about_two_lower_routes(self):
        result = choose_question(ranked(("unsupported",.31),(FEE,.3),(PAYMENT,.28)))
        self.assertEqual(result["reason"],"no_supported_close_pair")

    def test_analyst_can_suppress_follow_up(self):
        result = choose_question(ranked((FEE,.42),(PURCHASE,.39)),already_clear=True)
        self.assertEqual(result["reason"],"analyst_marked_issue_clear")

    @patch("workbench.candidates")
    def test_modes_share_shortlist_and_do_not_assign(self, get_candidates):
        get_candidates.return_value = ranked((PAYMENT,.42),(PURCHASE,.39))
        static = make_card(TEXT,object(),policy="static")
        adaptive = make_card(TEXT,object(),lambda *_: {"question":"not used"})
        self.assertEqual(static["candidates"],adaptive["candidates"])
        self.assertEqual(adaptive["clarification"]["question_id"],"payment-or-charge")
        self.assertNotIn("model_score", adaptive["candidates"][0])
        self.assertIn("suggested_clarification",static)
        self.assertEqual(adaptive["status"],"manual_review")
        self.assertNotIn("assigned_route",adaptive)
