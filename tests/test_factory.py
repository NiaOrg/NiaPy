# encoding=utf8
from unittest import TestCase

from niapy.util.factory import get_algorithm


class FactoryTestCase(TestCase):
    def test_case_insensitive_lookup(self):
        self.assertEqual(type(get_algorithm('jde')).__name__, 'SelfAdaptiveDifferentialEvolution')
        self.assertEqual(type(get_algorithm('JDE')).__name__, 'SelfAdaptiveDifferentialEvolution')

    def test_unknown_name_keeps_key_error(self):
        with self.assertRaises(KeyError) as ctx:
            get_algorithm('NoSuchAlgorithm')
        self.assertIn('NoSuchAlgorithm', str(ctx.exception))
        self.assertIn('DifferentialEvolution', str(ctx.exception))
