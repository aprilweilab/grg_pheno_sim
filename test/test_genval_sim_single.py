from grg_pheno_sim.effect_size import (
    sim_grg_causal_mutation,
    additive_effect_sizes,
    samples_to_individuals,
    normalize_genetic_values,
)
from grg_pheno_sim.model import grg_causal_mutation_model
import numpy
import os
import pandas
import pygrgl
import sys
import unittest

THIS_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(THIS_DIR)
from testing_utils import construct_grg

CLEANUP = True
INPUT_DIR = os.path.join(THIS_DIR, "input")

SEED = 42


class TestGenValSimSingle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grg_filename = construct_grg(
            output_file="test.genval_sim_single.grg", is_test_input=False
        )
        # test_additive_effect_sizes needs up edges
        cls.grg = pygrgl.load_immutable_grg(cls.grg_filename, load_up_edges=True)

    @classmethod
    def tearDownClass(cls):
        if CLEANUP:
            os.remove(cls.grg_filename)

    def test_effects(self):
        rng = numpy.random.default_rng(SEED)
        true_mean = 0.0
        true_var = 1.0
        num_causal = 1000
        model_normal = grg_causal_mutation_model("normal", mean=true_mean, var=true_var)
        trait_df_normal = sim_grg_causal_mutation(
            self.grg, num_causal=num_causal, model=model_normal, random_seed=SEED
        )

        sample_nodes_df = additive_effect_sizes(self.grg, trait_df_normal)
        assert len(sample_nodes_df) == 400
        # Update the expected result
        # sample_nodes_df.to_csv("expected/genval_sim_single.sample_df.csv", index=False)
        expected = pandas.read_csv("expected/genval_sim_single.sample_df.csv")
        pandas.testing.assert_frame_equal(expected, sample_nodes_df)

        # this combines the sample nodes into individual nodes
        individual_genetic_value_df = samples_to_individuals(sample_nodes_df)
        individual_genetic_value_df
        old_mean = individual_genetic_value_df["genetic_value"].mean()
        old_var = individual_genetic_value_df["genetic_value"].var()
        assert abs(old_mean - true_mean) > 0.1
        assert abs(old_var - true_var) > 0.1

        # Sets mean to 0 and variance to 1 by default
        normalized_genetic_value_df = normalize_genetic_values(
            individual_genetic_value_df, mean=true_mean, var=true_var
        )
        new_mean = normalized_genetic_value_df["genetic_value"].mean()
        new_var = normalized_genetic_value_df["genetic_value"].var()
        assert abs(new_mean - true_mean) < 0.1
        assert abs(new_var - true_var) < 0.1
