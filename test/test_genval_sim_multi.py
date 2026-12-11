from grg_pheno_sim.effect_size import (
    sim_grg_causal_mutation,
    additive_effect_sizes,
    samples_to_individuals,
    normalize_genetic_values,
)
from grg_pheno_sim.model import grg_causal_mutation_model
from grg_pheno_sim.split import split_genetic_values
from test_phenotype_sim.genetic_value_test import (
    split_sample_df,
    split_causal_mutation_df,
    split_normalized_genetic_values,
)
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


class TestGenValSimMulti(unittest.TestCase):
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

    def test1(self):
        rng = numpy.random.default_rng(SEED)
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
        assert len(sample_nodes_df_multi) == 800  # 2 * num_samples
        # Update the expected result
        # sample_nodes_df_multi.to_csv(expect_file("genval_sim_multi.sample_df.csv"), index=False)
        expected = pandas.read_csv(expect_file("genval_sim_multi.sample_df.csv"))
        pandas.testing.assert_frame_equal(expected, sample_nodes_df_multi)
