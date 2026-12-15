# encoding=utf8
from unittest import TestCase

import numpy as np

from niapy.util import get_argparser, get_args, get_args_dict
from niapy.util.factory import get_algorithm


class ArgParserTestCase(TestCase):
    def setUp(self):
        self.parser = get_argparser()

    def test_parser(self):
        self.assertTrue(self.parser)

    def test_getArgs(self):
        args = get_args(['-d', '10', '--max-evals', '100000000', '-a', 'SCA'])
        self.assertTrue(args)
        self.assertEqual(args.dimension, 10)
        self.assertEqual(args.max_evals, 100000000)
        self.assertEqual(args.algo, 'SCA')

    def test_getDictArgs(self):
        args = get_args_dict(['-d', '10', '--max-evals', '100000000', '-a', 'SCA'])
        self.assertTrue(args)
        self.assertEqual(args['dimension'], 10)
        self.assertEqual(args['max_evals'], 100000000)
        self.assertEqual(args['algo'], 'SCA')
        self.assertEqual(args['seed'], [None])

    def test_getDictArgs_seed(self):
        args = get_args_dict(['-d', '10', '--max-evals', '100000000', '-a', 'SCA', '--seed', '1'])
        self.assertTrue(args)
        self.assertEqual(args['dimension'], 10)
        self.assertEqual(args['max_evals'], 100000000)
        self.assertEqual(args['algo'], 'SCA')
        self.assertEqual(args['seed'], [1])

    def test_getDictArgs_seed_fine_two(self):
        args = get_args_dict(['-d', '10', '--max-evals', '100000000', '-a', 'SCA', '--seed', '1', '234', '231523'])
        self.assertTrue(args)
        self.assertEqual(args['dimension'], 10)
        self.assertEqual(args['max_evals'], 100000000)
        self.assertEqual(args['algo'], 'SCA')
        self.assertEqual(args['seed'], [1, 234, 231523])

    def test_default_algo_resolves(self):
        args = get_args([])
        self.assertEqual(args.algo, 'jDE')
        self.assertTrue(get_algorithm(args.algo))

    def test_max_evals_defaults_to_inf(self):
        self.assertEqual(get_args([]).max_evals, np.inf)
        self.assertEqual(get_args([]).max_iters, np.inf)

    def test_max_evals_accepts_int_and_inf(self):
        self.assertEqual(get_args(['--max-evals', '100']).max_evals, 100)
        self.assertEqual(get_args(['--max-evals', 'inf']).max_evals, np.inf)
        self.assertEqual(get_args(['--max-iters', 'inf']).max_iters, np.inf)
