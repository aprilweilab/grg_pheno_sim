"""
Test the full end-to-end pipeline methods, which does the steps:
* Simulate mutation effects
* Add up those effects by individual
* Simulate environmental noise
* Create/normalize/etc the final phenotypes
"""

from grg_pheno_sim.phenotype import (
    sim_phenotypes_StdOp,
    sim_phenotypes,
)
import numpy
import os
import pandas
import pygrgl
import sys
import unittest

# This notebook demonstrates the addition of environmental noise to the
# simulated genetic values to produce final phenotypes, offering two approaches:
# user-defined noise with explicit mean and covariance parameters, or
# heritability-based noise where the environmental variance is automatically
# scaled based on a specified h² value (demonstrated with h² = [0.25, 0.5]).
# Throughout the workflow, it normalizes the data, splits phenotypes by causal
# mutation, and validates the results through variance calculations and
# histograms to confirm that the simulated noise and phenotypes match the
# expected statistical properties.

THIS_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(THIS_DIR)
from testing_utils import construct_grg, expect_file

CLEANUP = True
SEED = 42


class TestFullPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grg_filename = construct_grg(
            output_file="test.pipeline.grg", is_test_input=False
        )
        cls.grg = pygrgl.load_immutable_grg(cls.grg_filename, load_up_edges=False)

    @classmethod
    def tearDownClass(cls):
        if CLEANUP:
            os.remove(cls.grg_filename)

    def test_pipeline_stdX(self):
        # Use standardized genotype matrix during simulation.
        h2 = 0.41
        df = sim_phenotypes_StdOp(self.grg, h2, random_seed=SEED)
        # Update expected results
        # phenotypes_df.to_csv(expect_file("pipeline.stdX_default.csv"), index=False)
        expected = pandas.read_csv(expect_file("pipeline.stdX_default.csv"))
        pandas.testing.assert_frame_equal(expected, df)

    def test_pipeline(self):
        h2 = 0.623
        df = sim_phenotypes(
            self.grg,
            num_causal=501,
            random_seed=SEED,
            normalize_phenotype=True,
            normalize_genetic_values_before_noise=True,
            heritability=h2,
            normalize_genetic_values_after=True,
        )
        # Update expected results
        # df.to_csv(expect_file("pipeline.normalize.csv"), index=False)
        expected = pandas.read_csv(expect_file("pipeline.normalize.csv"))
        pandas.testing.assert_frame_equal(expected, df)

    def test_pipeline_custom(self):
        df = sim_phenotypes(
            self.grg,
            num_causal=907,
            random_seed=SEED,
            normalize_phenotype=False,
            normalize_genetic_values_before_noise=False,
            normalize_genetic_values_after=False,
            # FIXME this should support passing into an array of values, and h2 should support passing in
            # an array of values, to get multi-variate support.
            user_mean=1,
            user_cov=3,
        )
        # Update expected results
        # df.to_csv(expect_file("pipeline.custom.csv"), index=False)
        expected = pandas.read_csv(expect_file("pipeline.custom.csv"))
        pandas.testing.assert_frame_equal(expected, df)
