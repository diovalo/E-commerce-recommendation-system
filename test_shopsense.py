import unittest
from unittest.mock import patch

import pandas as pd
import requests
from streamlit.testing.v1 import AppTest

import shopsense as shop


class ShopTests(unittest.TestCase):
    def setUp(cls):
        cls.df = shop.catalog(pd.read_csv("models/products.csv"))
        cls.recs = pd.read_csv("models/recs.csv.gz")

    def lookup(self, name, **args):
        return shop.lookup(self.df, self.recs, name, args)

    def test_search(self):
        rows = self.lookup(
            "search_products", query="headphones", max_price=50, min_stars=4
        )
        self.assertTrue(rows)
        for row in rows:
            self.assertTrue(0 < row["price"] <= 50 and row["stars"] >= 4)
        self.assertEqual(self.lookup("search_products", query="[nonexistent"), [])

    def test_compare(self):
        ids = self.df.asin[:2].tolist()
        self.assertEqual(
            [x["asin"] for x in self.lookup("compare_products", asins=ids)], ids
        )

    def test_similar(self):
        item = self.df.iloc[0]
        for method in ("tfidf", "w2v"):
            rows = self.lookup("similar_products", asin=item.asin, method=method)
            self.assertTrue(rows)
            for row in rows:
                self.assertEqual(row["categoryName"], item.categoryName)
                self.assertNotEqual(row["asin"], item.asin)

    def test_invalid_tool(self):
        with self.assertRaises(ValueError):
            self.lookup("unknown")

    @patch("shopsense.settings", return_value=("dummy", shop.DEFAULT_MODEL))
    @patch("shopsense.requests.post", side_effect=requests.Timeout("sensitive"))
    def test_timeout(self, *_):
        with self.assertRaises(shop.ChatError) as ctx:
            shop.complete([], True)
        self.assertNotIn("sensitive", str(ctx.exception))

    @patch("shopsense.settings", return_value=("dummy", shop.DEFAULT_MODEL))
    @patch("shopsense.complete")
    def test_dashboard(self, complete, _):
        complete.side_effect = [
            {
                "tool_calls": [
                    {
                        "id": "test",
                        "type": "function",
                        "function": {
                            "name": "search_products",
                            "arguments": '{"query":"laptop"}',
                        },
                    }
                ]
            },
            {"content": "T000000002"},
        ]
        app = AppTest.from_file(
            str(__import__("pathlib").Path(__file__).with_name("app.py")),
            default_timeout=45,
        ).run()
        self.assertFalse(app.exception)
        app.chat_input[0].set_value("laptop").run()
        self.assertFalse(app.exception)
        self.assertTrue(app.session_state.turns[0][2])
        next(b for b in app.button if b.label == "Clear conversation").click().run()
        self.assertFalse(app.session_state.turns)
        next(t for t in app.text_input if t.label == "Search for a product").set_value(
            "laptop"
        ).run()
        self.assertEqual(len(app.get("progress")), 20)
        next(t for t in app.text_input if t.label == "Search for a product").set_value(
            "["
        ).run()
        self.assertFalse(app.exception)
