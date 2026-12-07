import unittest
from unittest.mock import patch
import numpy as np
from workbench import hit_at_k, make_card
from planner import queue_plan


class WorkbenchTests(unittest.TestCase):
    def test_top_k_counts_the_recorded_label_once(self):
        p=np.array([[.6,.3,.1],[.5,.3,.2]])
        labels=np.array(["b","c"])
        routes=np.array(["a","b","c"])
        self.assertEqual(hit_at_k(p,routes,labels,2).tolist(),[True,False])

    @patch("workbench.candidates")
    def test_ai_cannot_route_or_change_the_menu(self,rank):
        rank.return_value=[{"route":"route-a","model_support_terms":["billing"]}]
        card=make_card("I called after noticing duplicate charges on my credit card statement.",
                       object(),lambda text,routes:{"status":"suggested_for_review","route":routes[0]})
        self.assertEqual(card["status"],"manual_review")
        self.assertEqual(card["candidates"],rank.return_value)
        self.assertNotIn("narrative",card)

    def test_planner_scales_only_observed_counts(self):
        counts={"accepted":20,"agreed":18}
        replay={"split_rows":{"test":100},"operating_points":{"0.95":{
            "evidence_router":{"test":counts},"tfidf_logistic":{"test":counts}}}}
        row=queue_plan(replay,1000)[0]
        self.assertEqual((row["suggestions"],row["suggestions_that_disagree"],row["no_suggestion"]),(200,20,800))
        with self.assertRaises(ValueError):
            queue_plan(replay,0)

    def test_empty_intake_requests_clarification(self):
        self.assertEqual(make_card("Help",object())["reason"],"insufficient_narrative")


if __name__=="__main__":
    unittest.main()
