import unittest

import main as m


class Example(unittest.TestCase):
    def test_contract(self):
        from synthetic import generate

        df = generate()
        m.validate(df)
        self.assertTrue(df.equals(generate()))
        with self.assertRaises(ValueError):
            m.validate(df.iloc[:10])
        df.loc[0, "age"] = float("nan")
        with self.assertRaises(ValueError):
            m.validate(df)
