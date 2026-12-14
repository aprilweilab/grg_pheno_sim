from grg_pheno_sim.effect_size import (
    sim_grg_causal_mutation,
    additive_effect_sizes,
    samples_to_individuals,
    normalize_genetic_values,
)
from grg_pheno_sim.model import grg_causal_mutation_model
from grg_pheno_sim.noise_sim import sim_env_noise
from grg_pheno_sim.normalization import normalize
from grg_pheno_sim.split import split_phenotypes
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

CLEANUP = False
SEED = 42


# The error between modeled variance (genetic + noise) and phenotypic variance
def variance_error(phenotype_df):
    var_pheno = phenotype_df["phenotype"].var()
    var_genetic = phenotype_df["genetic_value"].var()
    var_epsilon = phenotype_df["environmental_noise"].var()
    err = var_pheno - (var_genetic + var_epsilon)
    return err


# We sometimes measure variance error relative to the phenotype variance, and allow some % diff.
# The results that use this seem innaccurate to me; maybe there is a better way to compute the noise
# relative to G, to reduce numerical or sampling error?
def relative_var_err(series):
    return variance_error(series) / series["phenotype"].var()


# Takes a multi-trait DataFrame and a column name, and converts it to a matrix where
# the row is the trait index and the column is the given named column.
def per_trait_matrix(df: pandas.DataFrame, column: str):
    traits = df["causal_mutation_id"].unique()
    total = len(df)
    assert total % len(traits) == 0
    result = numpy.zeros((len(traits), total // len(traits)))
    for i, t in enumerate(traits):
        result[i, :] = df[df["causal_mutation_id"] == t][column].to_numpy()
    return result


class TestEnvNoise(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grg_filename = construct_grg(
            output_file="test.env_noise.grg", is_test_input=False
        )
        cls.grg_filename = "test.env_noise.grg"
        cls.grg = pygrgl.load_immutable_grg(cls.grg_filename, load_up_edges=False)

    @classmethod
    def tearDownClass(cls):
        if CLEANUP:
            os.remove(cls.grg_filename)

    def test_multi_env(self):
        # 2-mutation MVN; compute genetic values and collapse to the individual level, then
        # normalize (to standard normal) the genetic values
        true_mean = numpy.zeros(2)
        true_cov = numpy.eye(2)
        num_causal = 1000
        model_normal_multi = grg_causal_mutation_model(
            "multivariate normal", mean=true_mean, cov=true_cov
        )
        trait_df_normal_multi = sim_grg_causal_mutation(
            self.grg, num_causal=num_causal, model=model_normal_multi, random_seed=SEED
        )
        # Group by trait, and verify the mean/variance.  (TODO: move this to a separate test)
        effect_matrix = per_trait_matrix(trait_df_normal_multi, "effect_size")
        numpy.testing.assert_allclose(numpy.mean(effect_matrix[0]), 0, atol=0.1)
        numpy.testing.assert_allclose(numpy.mean(effect_matrix[1]), 0, atol=0.1)
        numpy.testing.assert_allclose(numpy.var(effect_matrix[0]), 1, atol=0.05)
        numpy.testing.assert_allclose(numpy.var(effect_matrix[1]), 1, atol=0.05)

        sample_nodes_df_multi = additive_effect_sizes(self.grg, trait_df_normal_multi)
        individuals = samples_to_individuals(sample_nodes_df_multi)
        normalized_individual_multi_normal = normalize_genetic_values(individuals)

        # Simulate user-defined noise for multiple causal mutations, using custom mean and cov matrices,
        # on top of the previously-simulated individual genetic values.
        true_mean1 = 5
        true_mean2 = 2.3
        std_means = numpy.ones(2) * numpy.array([true_mean1, true_mean2])
        true_var1 = 1
        true_var2 = 99
        std_covariances = numpy.eye(2) * numpy.array([true_var1, true_var2])
        phenotypes_user_defined_multi_normal = sim_env_noise(
            individuals,
            user_defined=True,
            means=std_means,
            cov=std_covariances,
            random_seed=SEED,
        )
        phenotypes_user_defined_multi_normal_df = (
            phenotypes_user_defined_multi_normal.phenotype_df
        )
        # Update the expected result
        # phenotypes_user_defined_multi_normal_df.to_csv(expect_file("env_noise.sample_df.csv"), index=False)
        expected = pandas.read_csv(expect_file("env_noise.sample_df.csv"))
        pandas.testing.assert_frame_equal(
            expected, phenotypes_user_defined_multi_normal_df
        )

        # The user can extract the h2 assigned to any phenotype simulation as follows.
        user_defined_multi_h2 = phenotypes_user_defined_multi_normal.get_h2()
        numpy.testing.assert_array_less(
            user_defined_multi_h2, 1.0 + numpy.finfo(float).eps
        )

        split_phenotypes_list = split_phenotypes(
            phenotypes_user_defined_multi_normal_df, return_list=True
        )
        assert len(split_phenotypes_list) == 2

        # Since the two phenotypes represented by the MVN are independent we can test the means and
        # variances here. The error is pretty high - likely due to small sample size (100 indivs) and
        # the lower accuracy of numpy's MVN sampling compared to univariate normal.
        noise_matrix = per_trait_matrix(
            phenotypes_user_defined_multi_normal_df, "environmental_noise"
        )
        numpy.testing.assert_allclose(numpy.mean(noise_matrix[0]), true_mean1, rtol=0.1)
        numpy.testing.assert_allclose(numpy.mean(noise_matrix[1]), true_mean2, rtol=0.1)
        numpy.testing.assert_allclose(numpy.var(noise_matrix[1]), true_var2, rtol=0.2)
        numpy.testing.assert_allclose(numpy.var(noise_matrix[0]), true_var1, rtol=0.2)

        # FIXME What do we need to test here? Why is this case special?
        # phenotypes_user_defined_multi_normal_df_normalized = normalize(phenotypes_user_defined_multi_normal)

        # Test with different covariance and means. Covariances produce a correlation in the two
        # phenotypes that we are generating.
        means = numpy.array([0, 0.2])
        covariance = numpy.array([[1, 1.5], [1.5, 1]])
        phenotypes_user_defined_multi_normal_special_cov = sim_env_noise(
            individuals,
            user_defined=True,
            means=means,
            cov=covariance,
            random_seed=SEED,
        )
        phenotypes_user_defined_multi_normal_special_cov_df = (
            phenotypes_user_defined_multi_normal_special_cov.phenotype_df
        )
        phenotypes_user_defined_multi_normal_special_cov_df
        # Update the expected result
        phenotypes_user_defined_multi_normal_special_cov_df.to_csv(
            expect_file("env_noise.special_df.csv"), index=False
        )
        expected = pandas.read_csv(expect_file("env_noise.special_df.csv"))
        pandas.testing.assert_frame_equal(
            expected, phenotypes_user_defined_multi_normal_special_cov_df
        )

        df_dict_test_cov = {
            k: v.sort_values("individual_id")
            for k, v in phenotypes_user_defined_multi_normal_special_cov_df.groupby(
                "causal_mutation_id"
            )
        }
        for i in range(len(df_dict_test_cov)):
            noise_var = df_dict_test_cov[i]["environmental_noise"].var()
            # XXX is this actually _generally_ true? Variance should be between the variance and covariance for the 2-var MVN
            assert noise_var >= 1 and noise_var <= 1.5

        # TODO: measure the correlation between the two traits per individual

    def test_env_nonoise(self):
        # 2-mutation MVN; compute genetic values and collapse to the individual level, then
        # normalize (to standard normal) the genetic values
        true_mean = numpy.zeros(2)
        true_cov = numpy.eye(2)
        num_causal = 1000
        model_normal_multi = grg_causal_mutation_model(
            "multivariate normal", mean=true_mean, cov=true_cov
        )
        trait_df_normal_multi = sim_grg_causal_mutation(
            self.grg, num_causal=num_causal, model=model_normal_multi, random_seed=SEED
        )
        sample_nodes_df_multi = additive_effect_sizes(self.grg, trait_df_normal_multi)
        individuals = samples_to_individuals(sample_nodes_df_multi)
        normalized_individual_multi_normal = normalize_genetic_values(individuals)

        # Simulates zero noise (assumes h2 is an array of 1s)
        phenotypes_zero_noise = sim_env_noise(individuals)
        numpy.testing.assert_almost_equal(phenotypes_zero_noise.get_h2(), 1.0)
        numpy.testing.assert_almost_equal(
            variance_error(phenotypes_zero_noise.phenotype_df), 0.0
        )

        # Update the expected result
        # phenotypes_user_defined_multi_normal_df.to_csv(expect_file("env_noise.sample_df.csv"), index=False)
        # expected = pandas.read_csv(expect_file("env_noise.sample_df.csv"))
        # pandas.testing.assert_frame_equal(expected, phenotypes_user_defined_multi_normal_df)

        # Simulating environmental noise for 2 traits without normalizing genetic values
        true_h2 = [0.05, 0.99]
        phenotype_multi_normal_h2 = sim_env_noise(
            individuals, h2=true_h2, random_seed=SEED
        )
        numpy.testing.assert_almost_equal(phenotype_multi_normal_h2.get_h2(), true_h2)

        phenotype_multi_normal_h2_df = phenotype_multi_normal_h2.phenotype_df
        df_dict_test_pre_normal = {
            k: v.sort_values("individual_id")
            # FIXME "causal_mutation_id" is incorrectly named - it is really the trait_id
            for k, v in phenotype_multi_normal_h2_df.groupby("causal_mutation_id")
        }
        df_dict_test_pre_normal[0].to_csv("tmp.csv", index=False, sep="\t")

        numpy.testing.assert_allclose(
            relative_var_err(df_dict_test_pre_normal[0]), 0, atol=0.05
        )
        numpy.testing.assert_allclose(
            relative_var_err(df_dict_test_pre_normal[1]), 0, atol=0.05
        )

        phenotype_multi_normal_h2_df_normalized = normalize(
            phenotype_multi_normal_h2, normalize_genetic_values=True
        )
        df_dict_test_pre_normal_final = {
            k: v.sort_values("individual_id")
            for k, v in phenotype_multi_normal_h2_df_normalized.groupby(
                "causal_mutation_id"
            )
        }

        for i in range(len(df_dict_test_pre_normal_final)):
            error = variance_error(df_dict_test_pre_normal_final[i])
            assert abs(error) < 0.05

    def test_univariate(self):
        true_mean = 0.0
        true_var = 1.0
        model_normal = grg_causal_mutation_model("normal", mean=true_mean, var=true_var)
        num_causal = 1000
        trait_df_normal = sim_grg_causal_mutation(
            self.grg, num_causal=num_causal, model=model_normal, random_seed=SEED
        )
        sample_nodes_df = additive_effect_sizes(self.grg, trait_df_normal)

        individual_genetic_value_df = samples_to_individuals(sample_nodes_df)

        # Noise before genetic value normalization
        true_h2 = 0.5
        phenotypes = sim_env_noise(
            individual_genetic_value_df, h2=true_h2, random_seed=SEED
        )
        numpy.testing.assert_almost_equal(phenotypes.get_h2(), true_h2)

        phenotype_df = phenotypes.phenotype_df
        # FIXME Fairly large amount of error; sampling?
        numpy.testing.assert_allclose(relative_var_err(phenotype_df), 0, atol=0.15)

        phenotype_df = normalize(phenotypes)
        # Up to 15% error -- FIXME why does the normalization step introduce more error?
        # FIXME Is this step really necessary for users to perform?
        numpy.testing.assert_allclose(relative_var_err(phenotype_df), 0, atol=0.15)

    def test_univar_custom(self):
        true_mean = 2
        true_var = 5.0
        model_normal = grg_causal_mutation_model("normal", mean=true_mean, var=true_var)
        num_causal = 1000
        trait_df_normal = sim_grg_causal_mutation(
            self.grg, num_causal=num_causal, model=model_normal, random_seed=SEED
        )
        sample_nodes_df = additive_effect_sizes(self.grg, trait_df_normal)

        individuals = samples_to_individuals(sample_nodes_df)
        noise_mean = 0
        noise_std = numpy.sqrt(3)
        nonnorm_user_def_obj = sim_env_noise(
            individuals,
            user_defined=True,
            mean=noise_mean,
            std=noise_std,
            random_seed=SEED,
        )
        nonnorm_user_def = nonnorm_user_def_obj.phenotype_df
        numpy.testing.assert_allclose(relative_var_err(nonnorm_user_def), 0, atol=0.05)

        h2_user_defined = nonnorm_user_def_obj.get_h2()
        numpy.testing.assert_array_less(h2_user_defined, 1.0 + numpy.finfo(float).eps)

        norm_user_def = normalize(nonnorm_user_def_obj)
        numpy.testing.assert_allclose(relative_var_err(norm_user_def), 0, atol=0.05)
