from grg_pheno_sim.effect_size import sim_grg_causal_mutation, convert_to_effect_output
from grg_pheno_sim.model import grg_causal_mutation_model
from grg_pheno_sim.split import split_effect_sizes
from scipy.stats import norm
import numpy
import os
import pandas
import pygrgl
import sys
import unittest

THIS_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(THIS_DIR)
from testing_utils import construct_grg, expect_file

CLEANUP = True
INPUT_DIR = os.path.join(THIS_DIR, "input")

SEED = 42


class TestSimEffectSizes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grg_filename = construct_grg(
            output_file="test.sim_effect_sizes.grg", is_test_input=False
        )
        cls.grg = pygrgl.load_immutable_grg(cls.grg_filename, load_up_edges=False)

    @classmethod
    def tearDownClass(cls):
        if CLEANUP:
            os.remove(cls.grg_filename)

    def test_normal_model(self):
        rng = numpy.random.default_rng(SEED)
        true_mean = 0.0
        true_var = 1.0
        model_normal = grg_causal_mutation_model("normal", mean=true_mean, var=true_var)
        num_causal = 1000
        effect_sizes = model_normal.sim_effect_size(num_causal, rng)

        # Update the expected result
        # numpy.savetxt(expect_file("sim_effect_sizes.norm.txt"), effect_sizes)
        expected = numpy.loadtxt(expect_file("sim_effect_sizes.norm.txt"))
        numpy.testing.assert_allclose(expected, effect_sizes)

        trait_df_normal = sim_grg_causal_mutation(
            self.grg, num_causal=num_causal, model=model_normal, random_seed=SEED
        )
        # Update the expected result
        # trait_df_normal.to_csv(expect_file("sim_effect_sizes.norm_df.csv", index=False)
        expected = pandas.read_csv(expect_file("sim_effect_sizes.norm_df.csv"))
        pandas.testing.assert_frame_equal(expected, trait_df_normal)

        # If we want mutation data for each mutation with a non-zero effect
        # size, then the following function saves the required data including
        # alternate allele, reference allele, and position in a .par file with
        # the given name in the same directory.
        path = "effect_sizes_sample.par"
        convert_to_effect_output(trait_df_normal, self.grg, path)
        effects_with_muts = pandas.read_csv(path, sep="\t")
        # Update expected result
        expected = pandas.read_csv(expect_file(path), sep="\t")
        pandas.testing.assert_frame_equal(expected, effects_with_muts)

        # When we fit a normal distribution to the effect sizes, the mean and standard deviation
        # should be close to what we specified.
        mean, std = norm.fit(trait_df_normal["effect_size"])
        self.assertTrue(abs(mean - true_mean) < 0.1)
        self.assertTrue(abs(std - (true_var**2)) < 0.1)

    # Use exponential distribution model instead of normal.
    def test_exp_dist_model(self):
        rng = numpy.random.default_rng(SEED)
        true_scale = 2.0
        model_exp = grg_causal_mutation_model("exponential", scale=true_scale)
        num_causal = 1000
        effect_sizes = model_exp.sim_effect_size(num_causal, rng)
        estimated_scale = numpy.mean(effect_sizes)
        self.assertTrue(abs(estimated_scale - true_scale) < 0.1)

        trait_df_exp = sim_grg_causal_mutation(
            self.grg, num_causal=num_causal, model=model_exp, random_seed=SEED
        )
        # Update the expected result
        # trait_df_exp.to_csv(expect_file("sim_effect_sizes.exp_df.csv"), index=False)
        expected = pandas.read_csv(expect_file("sim_effect_sizes.exp_df.csv"))
        pandas.testing.assert_frame_equal(expected, trait_df_exp)

    # The fixed distribution model for causal mutation simulation.
    def test_fixed_dist_model(self):
        rng = numpy.random.default_rng(SEED)
        val_1 = 1.0
        model_fixed = grg_causal_mutation_model("fixed", value=val_1)
        # This should produce values of -1 or 1
        model_fixed_inv = grg_causal_mutation_model(
            "fixed", value=val_1, random_sign=True
        )
        num_causal = 1000
        effect_sizes = model_fixed.sim_effect_size(num_causal, rng)
        assert all(effect_sizes == 1)
        effect_sizes_inv = model_fixed_inv.sim_effect_size(num_causal, rng)
        assert all(numpy.abs(effect_sizes_inv) == 1)

        trait_df_fixed = sim_grg_causal_mutation(
            self.grg, num_causal=num_causal, model=model_fixed, random_seed=SEED
        )
        # Update the expected result
        # trait_df_fixed.to_csv(expect_file("sim_effect_sizes.fixed_df.csv"), index=False)
        expected = pandas.read_csv(expect_file("sim_effect_sizes.fixed_df.csv"))
        pandas.testing.assert_frame_equal(expected, trait_df_fixed)

        trait_df_fixedinv = sim_grg_causal_mutation(
            self.grg, num_causal=num_causal, model=model_fixed_inv, random_seed=SEED
        )
        # Update the expected result
        # trait_df_fixedinv.to_csv(expect_file("sim_effect_sizes.fixedinv_df.csv"), index=False)
        expected = pandas.read_csv(expect_file("sim_effect_sizes.fixedinv_df.csv"))
        pandas.testing.assert_frame_equal(expected, trait_df_fixedinv)

    # The multivariate normal distribution, first with two causal mutations
    # and then with three causal mutations.
    def test_mvn_dist_model(self):
        rng = numpy.random.default_rng(SEED)
        # The two means
        mean_multi = numpy.array([1, 5])
        cov_multi = numpy.eye(2)  # identity covariance matrix
        model_multi_normal_two = grg_causal_mutation_model(
            "multivariate normal", mean=mean_multi, cov=cov_multi
        )
        num_causal = 1000

        effect_sizes = model_multi_normal_two.sim_effect_size(num_causal, rng)
        assert effect_sizes.shape == (num_causal, 2)
        assert abs(numpy.mean(effect_sizes[:, 0]) - mean_multi[0]) < 0.1
        assert abs(numpy.mean(effect_sizes[:, 1]) - mean_multi[1]) < 0.1

        trait_df_multi_normal_two = sim_grg_causal_mutation(
            self.grg,
            num_causal=num_causal,
            model=model_multi_normal_two,
            random_seed=SEED,
        )
        # Update the expected result
        # trait_df_multi_normal_two.to_csv(expect_file("sim_effect_sizes.mvn2_df.csv"), index=False)
        expected = pandas.read_csv(expect_file("sim_effect_sizes.mvn2_df.csv"))
        pandas.testing.assert_frame_equal(expected, trait_df_multi_normal_two)

        # TODO: is there a good reason to test this, beyond the convert... call above?
        # path = "effect_sizes_multi_sample.par"
        # convert_to_effect_output(trait_df_multi_normal_two, self.grg, path)

        split_df = split_effect_sizes(trait_df_multi_normal_two, return_list=True)
        assert len(split_df) == 2
        num_traits = trait_df_multi_normal_two["causal_mutation_id"].nunique()
        assert num_traits == 2

    # The multivariate exponential distribution (for two causal mutations)
    def test_mvexp_dist_model(self):
        rng = numpy.random.default_rng(SEED)
        scale_multi = [1, 2]
        model_multi_exp_two = grg_causal_mutation_model(
            "multivariate exponential", scales=scale_multi
        )
        num_causal = 1000
        effect_sizes = model_multi_exp_two.sim_effect_size(num_causal, rng)
        assert effect_sizes.shape == (num_causal, 2)
        assert abs(numpy.mean(effect_sizes[:, 0]) - scale_multi[0]) < 0.1
        assert abs(numpy.mean(effect_sizes[:, 1]) - scale_multi[1]) < 0.1

        trait_df_multi_exp_two = sim_grg_causal_mutation(
            self.grg, num_causal=num_causal, model=model_multi_exp_two, random_seed=SEED
        )
        # Update the expected result
        # trait_df_multi_exp_two.to_csv(expect_file("sim_effect_sizes.mvexp2_df.csv"), index=False)
        expected = pandas.read_csv(expect_file("sim_effect_sizes.mvexp2_df.csv"))
        pandas.testing.assert_frame_equal(expected, trait_df_multi_exp_two)
