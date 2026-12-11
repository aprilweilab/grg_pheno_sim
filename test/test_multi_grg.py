from grg_pheno_sim.model import grg_causal_mutation_model
from grg_pheno_sim.multi_grg_phenotype import sim_phenotypes_multi_grg
import os
import pandas
import sys
import shutil
import unittest

THIS_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(THIS_DIR)
from testing_utils import construct_grg, expect_file

CLEANUP = True
INPUT_DIR = os.path.join(THIS_DIR, "input")

SEED = 42


# TODO: this is just a port of the demo right now, but it would be better to split
# a GRG than to make copies of the same one, for illustrating multiple GRG support.
class TestGenValSimSingle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        grg_fn1 = construct_grg(output_file="test.multi1.grg", is_test_input=False)
        grg_fn2 = "test.multi2.grg"
        assert os.path.isfile(grg_fn1)
        shutil.copyfile(grg_fn1, grg_fn2)
        assert os.path.isfile(grg_fn2)
        grg_fn3 = "test.multi3.grg"
        shutil.copyfile(grg_fn1, grg_fn3)
        assert os.path.isfile(grg_fn3)
        cls.grg_filenames = [grg_fn1, grg_fn2, grg_fn2]

    @classmethod
    def tearDownClass(cls):
        if CLEANUP:
            for fn in cls.grg_filenames:
                if os.path.isfile(fn):
                    os.remove(fn)

    def test_univariate_norm(self):
        # NOTE: It is necessary for each GRG to have the same number of samples.
        model_type = "normal"
        mean = 0
        var = 1
        model = grg_causal_mutation_model(model_type, mean=mean, var=var)

        num_causal_per_file = 1000
        normalize_phenotype = True  # set check to True if we want phenotypes normalized
        normalize_genetic_values_before_noise = False
        heritability = 0.33
        load_all_into_RAM = True
        multi_grg_uni_phenotypes = sim_phenotypes_multi_grg(
            self.grg_filenames[:2],
            model,
            num_causal_per_file,
            SEED,
            normalize_phenotype=normalize_phenotype,
            load_all_ram=load_all_into_RAM,
            normalize_genetic_values_before_noise=normalize_genetic_values_before_noise,
            heritability=heritability,
        )
        # Update the expected result
        # multi_grg_uni_phenotypes.to_csv(expect_file("multi_grg.uni_normal.csv"), index=False)
        expected = pandas.read_csv(expect_file("multi_grg.uni_normal.csv"))
        pandas.testing.assert_frame_equal(expected, multi_grg_uni_phenotypes)

    # Use default values for parameters
    def test_univariate_def(self):
        # We HAVE to specify this, otherwise the behavior of sim_phenotypes_multi_grg() expects "custom noise",
        # instead of h^2 defining the amount of "noise" (non-genetic effect)
        h2 = 0.33
        multi_grg_uni_phenotypes_default = sim_phenotypes_multi_grg(
            self.grg_filenames[:2], heritability=h2
        )
        # Update the expected result
        # multi_grg_uni_phenotypes_default.to_csv(expect_file("multi_grg.uni_def.csv"), index=False)
        expected = pandas.read_csv(expect_file("multi_grg.uni_def.csv"))
        pandas.testing.assert_frame_equal(expected, multi_grg_uni_phenotypes_default)

    # Binary phenotypes
    def test_binary_phen(self):
        model_type = "normal"
        mean = 0
        var = 1
        model = grg_causal_mutation_model(model_type, mean=mean, var=var)
        num_causal_per_file = 1000
        normalize_genetic_values_before_noise = False
        binary = True
        population_prevalence = 0.2
        heritability = 0.33
        load_all_into_RAM = True
        multi_grg_uni_bin_phenotypes = sim_phenotypes_multi_grg(
            self.grg_filenames[:2],
            model,
            num_causal_per_file,
            SEED,
            load_all_ram=load_all_into_RAM,
            binary=binary,
            population_prevalence=population_prevalence,
            normalize_genetic_values_before_noise=normalize_genetic_values_before_noise,
            heritability=heritability,
        )
        # Update the expected result
        # multi_grg_uni_bin_phenotypes.to_csv(expect_file("multi_grg.uni_binary.csv"), index=False)
        expected = pandas.read_csv(expect_file("multi_grg.uni_binary.csv"))
        pandas.testing.assert_frame_equal(expected, multi_grg_uni_bin_phenotypes)

        binary_list = multi_grg_uni_bin_phenotypes["phenotype"]
        num_zeros = (binary_list == 0).sum()
        num_ones = (binary_list == 1).sum()
        assert len(binary_list) == num_zeros + num_ones

    # Standardized genotype-matrix for multi-GRG phenotype simulation
    def test_std(self):
        num_causal_per_file = 1000
        heritability = 0.33

        standardized_multi_grg_ram = sim_phenotypes_multi_grg(
            self.grg_filenames[:2],
            num_causal_per_file=num_causal_per_file,
            random_seed=SEED,
            load_all_ram=True,
            heritability=heritability,
            standardized=True,
        )
        # Update the expected result
        # standardized_multi_grg_ram.to_csv(expect_file("multi_grg.standardized.csv"), index=False)
        expected = pandas.read_csv(expect_file("multi_grg.standardized.csv"))
        pandas.testing.assert_frame_equal(expected, standardized_multi_grg_ram)

        standardized_multi_grg_seq = sim_phenotypes_multi_grg(
            self.grg_filenames[:2],
            num_causal_per_file=num_causal_per_file,
            random_seed=SEED,
            load_all_ram=False,
            heritability=heritability,
            standardized=True,
        )
        expected = pandas.read_csv(expect_file("multi_grg.standardized.csv"))
        pandas.testing.assert_frame_equal(expected, standardized_multi_grg_seq)
