import unittest
from local_review import review, validate


class LocalReviewTests(unittest.TestCase):
    def test_grounded_span_not_text(self):
        x = "The statement shows the same charge twice."
        r = validate({"route":"Billing","evidence":"the same charge twice"},x,["Billing"])
        self.assertEqual(r["status"],"suggested_for_review")
        self.assertEqual(x[r["evidence_span"]["start"]:r["evidence_span"]["end"]],"the same charge twice")
        self.assertNotIn("evidence",r)

    def test_no_hallucinated_quote_or_route(self):
        x = "The statement shows the same charge twice."
        for answer in ({"route":"Billing","evidence":"a different charge"}, {"route":"Unknown","evidence":"the same charge twice"}):
            self.assertEqual(validate(answer,x,["Billing"])["status"],"manual_review")

    def test_only_loopback(self):
        with self.assertRaises(ValueError):
            review("example",["Billing"],"http://127.0.0.1.example.org/v1/chat/completions","local")


if __name__ == "__main__":
    unittest.main()
