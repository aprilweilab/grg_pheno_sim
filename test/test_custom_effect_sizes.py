from grg_pheno_sim.phenotype import sim_phenotypes_custom
import numpy
import os
import pandas
import pygrgl
import random
import sys
import unittest

THIS_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(THIS_DIR)
from testing_utils import construct_grg, expect_file

CLEANUP = True
INPUT_DIR = os.path.join(THIS_DIR, "input")

SEED = 42


class TestCustomEffects(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grg_filename = construct_grg(
            output_file="test.genval_sim_multi.grg", is_test_input=False
        )
        cls.grg = pygrgl.load_immutable_grg(cls.grg_filename, load_up_edges=False)

    @classmethod
    def tearDownClass(cls):
        if CLEANUP:
            os.remove(cls.grg_filename)

    # FIXME: why do we need multiple ways to provide custom effects? Surely one is enough.
    def test_custom_from_list(self):
        numpy.random.seed(SEED)
        M = self.grg.num_mutations
        effect_sizes = numpy.random.randn(M)
        # We first show custom effect sizes contained within a list.
        normalize_genetic_values_before_noise = True
        heritability = 0.33
        phenotypes_df = sim_phenotypes_custom(
            self.grg,
            effect_sizes.tolist(),
            normalize_genetic_values_before_noise=normalize_genetic_values_before_noise,
            heritability=heritability,
        )
        # Update the expected result
        # phenotypes_df.to_csv(expect_file("custom_effects.fromlist_df.csv"), index=False)
        expected = pandas.read_csv(expect_file("custom_effects.fromlist_df.csv"))
        pandas.testing.assert_frame_equal(expected, phenotypes_df)

    def test_custom_from_dict(self):
        numpy.random.seed(SEED)
        M = self.grg.num_mutations
        effect_sizes = numpy.random.randn(M)
        mutation_dict = {i: effect_sizes[i] for i in range(M)}  # dictionary input
        normalize_genetic_values_before_noise = True
        heritability = 0.33
        phenotypes_df = sim_phenotypes_custom(
            self.grg,
            mutation_dict,
            normalize_genetic_values_before_noise=normalize_genetic_values_before_noise,
            heritability=heritability,
        )
        # We can use the same expected values - how we input should not matter
        expected = pandas.read_csv(expect_file("custom_effects.fromlist_df.csv"))
        pandas.testing.assert_frame_equal(expected, phenotypes_df)

    def test_custom_df(self):
        numpy.random.seed(SEED)
        M = self.grg.num_mutations
        effect_sizes = numpy.random.randn(M)
        mutation_dict = {i: effect_sizes[i] for i in range(M)}  # dictionary input
        input_df = pandas.DataFrame(
            list(mutation_dict.items()), columns=["mutation_id", "effect_size"]
        )
        normalize_genetic_values_before_noise = True
        heritability = 0.33
        phenotypes_df = sim_phenotypes_custom(
            self.grg,
            input_df,
            normalize_genetic_values_before_noise=normalize_genetic_values_before_noise,
            heritability=heritability,
        )
        # We can use the same expected values - how we input should not matter
        expected = pandas.read_csv(expect_file("custom_effects.fromlist_df.csv"))
        pandas.testing.assert_frame_equal(expected, phenotypes_df)

        # Custom noise
        normalize_genetic_values_before_noise = True
        mean_1 = 0
        std_1 = 1
        phenotypes_df_user_noise = sim_phenotypes_custom(
            self.grg,
            input_df,
            normalize_genetic_values_before_noise=normalize_genetic_values_before_noise,
            # FIXME these are poorly named. These are the mean/cov passed to the noise generator
            user_mean=mean_1,
            user_cov=std_1,
        )
        # Update the expected result
        phenotypes_df_user_noise.to_csv(
            expect_file("custom_effects.noisy_df.csv"), index=False
        )
        expected = pandas.read_csv(expect_file("custom_effects.noisy_df.csv"))
        pandas.testing.assert_frame_equal(expected, phenotypes_df_user_noise)
