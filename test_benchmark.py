import unittest
import numpy as np

from benchmark import models, predict, select, threshold, wilson
from build_sample import scrub


class RouterTests(unittest.TestCase):
    def test_calibration_does_not_split_ties(self):
        p = np.array(["a"] * 100)
        y = np.array(["a"] * 50 + ["b"] * 50)
        s = np.array([.9] * 50 + [.8] * 50)
        ok = np.ones(100, bool)
        t = threshold(p, s, ok, y, .95)
        self.assertEqual(t, .9)
        self.assertEqual(select((p, s, ok), t).sum(), 50)
        s[:] = .9
        self.assertIsNone(threshold(p, s, ok, y, .95))
        self.assertEqual(select((p, s, ok), None).sum(), 0)

    def test_evidence_must_appear_in_text(self):
        y = ["one"] * 12 + ["two"] * 12
        x = ["charged annual fee statement"] * 12 + ["stolen unauthorized card purchase"] * 12
        fitted = models()
        for model in fitted:
            model.fit(x, y)
        a = "stolen unauthorized card purchase"
        r, spans = predict(fitted, [a, "banana orchard"])
        self.assertTrue(spans[0])
        self.assertEqual(spans[1], [])
        self.assertFalse(r["evidence_router"][2][1])
        self.assertIn(a[spans[0][0][0]:spans[0][0][1]], {"stolen", "unauthorized", "card", "purchase"})

    def test_scrub_and_empty_interval(self):
        s = scrub("Email a@mail.com for card 10011122.")
        self.assertNotIn("mail.com", s)
        self.assertNotIn("10011122", s)
        self.assertIsNone(wilson(0, 0))


if __name__ == "__main__":
    unittest.main()
