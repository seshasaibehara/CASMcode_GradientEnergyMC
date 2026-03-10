__author__ = "Sesha Sai Behara"

import sys
import json
import argparse
import numpy as np
from tqdm import tqdm
import libcasm.xtal as casmxtal
import libcasm.monte as casmmonte
import libcasm.composition as casmcomp
import libcasm.casmglobal as casmglobal
import libcasm.clexmonte as casmclexmonte
import libcasm.configuration as casmconfig
import libcasm.monte.methods as casmmontemethods


def run_gradient_energy_coefficients_monte_carlo(
    input: dict, compile_clexulator_only=False
) -> None:
    """Run the gradient energy coefficients monte carlo implementation

    Parameters
    ----------
    input : dict

    Returns
    -------
    None

    """

    # =======================================================================================
    # ===Inputs to Monte Carlo===============================================================
    T = input["T"]
    beta = 1 / (casmglobal.KB * T)
    num_passes = input["num_passes"]
    equilibrium_passes = input["equilibrium_passes"]
    mean_param_chem_pot = np.array(input["mean_param_chem_pot"])
    wavelength_of_param_chem_pot_k = input["wavelength_of_param_chem_pot_k"]

    # Note that now you are explicitly controlling chemical potentials of multiple sublattices
    # amplitudes_of_param_chem_pot[i] will be amplitude of sublattice i
    amplitude_cosine_of_param_chem_pot = np.array(
        input["amplitude_cosine_of_param_chem_pot"]
    )
    amplitude_sine_of_param_chem_pot = np.array(
        input["amplitude_sine_of_param_chem_pot"]
    )

    # Note that the k is defined as 1/lambda_k NOT 2\pi/lambda_k
    sample_amplitudes_of_occupation = False
    if "ks_to_sample_amplitudes_of_occupation" in input.keys():
        ks_to_sample_amplitudes_of_occupation = np.array(
            input["ks_to_sample_amplitudes_of_occupation"]
        )
        sample_amplitudes_of_occupation = True

    output_file_name = input["output_file_name"]

    run_system_file_name = input["run_system_file_name"]
    search_path_for_clex = input["search_path_for_clex"]

    transf_mat = np.array(input["transf_mat"])

    # read run_system
    with open(run_system_file_name, "r") as f:
        run_system = json.load(f)
    # =======================================================================================

    # =======================================================================================
    # ===Make chemical potential according to z-coord========================================
    # should give a sin + consine chemical potential along z
    # should get the chemical potential depending on the position of the z-coord
    # MC should be run in the supercell which stacks along z
    def cosine_sine_chemical_potential(
        z_cart, mean_chem_pot, amplitude_cos, amplitude_sin, lambda_k
    ) -> float:
        """Construct a cosine chemical potential wave.
        The chemical potential wave is set along the z-dir
        of the cubic supercell

        Parameters
        ----------
        cart_z : float
        mean_chem_pot : float
        amplitude_cos : float
        amplitude_sin : float
        lambda_k : float

        Returns
        -------
        float

        """
        return (
            mean_chem_pot
            + (amplitude_cos * np.cos(2 * np.pi * z_cart / lambda_k))
            + (amplitude_sin * np.sin(2 * np.pi * z_cart / lambda_k))
        )

    # =======================================================================================
    # ===Run initially to compile clexulator=================================================
    # configure to make clexulator compilation work
    # only needed when compiling clexulator for the first time
    # uncomment when clexulator compilation fails
    if compile_clexulator_only:
        import casm.bset as casmbset

        casmbset.autoconfigure()
        system = casmclexmonte.System.from_dict(
            data=run_system, search_path=[search_path_for_clex]
        )
        return
    # =======================================================================================

    # =======================================================================================
    # ===Get required classes for MC=========================================================
    system = casmclexmonte.System.from_dict(
        data=run_system, search_path=[search_path_for_clex]
    )

    prim = system.prim

    supercell = casmconfig.Supercell(
        prim=prim, transformation_matrix_to_super=transf_mat
    )
    n_unitcells = supercell.n_unitcells

    # Extract required composition manipulation variables
    composition_calculator = system.composition_calculator
    composition_converter = system.composition_converter
    random_number_generator = casmmonte.RandomNumberGenerator()
    # =======================================================================================

    # =======================================================================================
    # ====Initial State======================================================================
    # Make the initial configuration
    # print("Number of atoms: ", 2 * np.linalg.det(transf_mat)) # There are 2 atoms per prim
    # print("Superlattice:\n", xtal_prim.lattice().column_vector_matrix() @ transf_mat)
    initial_configuration = casmconfig.Configuration(
        supercell=supercell,
        dof_values=None,  # When None everything will be zero
    )

    if "Hstrain" in [dof.dofname() for dof in prim.xtal_prim.global_dof()]:
        # Only if Hstrain is a dof in your prim
        # read the required dof values from the input file
        strain_dof_vector = np.array(input["strain_dof_vector"])
        strain_dof_basis_type = input["strain_dof_basis_type"]

        # And set them
        if strain_dof_basis_type == "prim_basis":
            initial_configuration.set_global_dof_values(
                key="Hstrain", dof_values=strain_dof_vector
            )
        if strain_dof_basis_type == "standard_basis":
            initial_configuration.set_global_standard_dof_values(
                key="Hstrain", standard_dof_values=strain_dof_vector
            )

    config_dof_values = (
        initial_configuration.dof_values
    )  # these will keep getting updated

    # Use the initial_configuration to make a MonteCarloState
    mc_state = casmclexmonte.MonteCarloState(configuration=initial_configuration)
    state_data = casmclexmonte.StateData(system=system, state=mc_state)
    convert = state_data.convert  # used for supercell conversions

    # initial cluster expansion constructed with inital_mc_state
    # Please note that it's built from the initial configuration
    # But you can set dofs in cluster expansion to update it automatically
    cluster_expansion = system.clex(state=mc_state, key="formation_energy")

    # =======================================================================================
    # ====Averages to collect================================================================
    average_param_comp = np.array([0.0])
    average_variance_of_param_comp = np.array([0.0])

    average_occupation = np.zeros(config_dof_values.occupation().shape)

    average_potential_energy_per_supercell = 0.0
    average_formation_energy_per_supercell = 0.0

    ## these averages are collected using Fourier transformations
    if sample_amplitudes_of_occupation:
        average_amplitudes_of_occupation_cosine = np.zeros(
            ks_to_sample_amplitudes_of_occupation.shape
        )
        average_amplitudes_of_occupation_sine = np.zeros(
            ks_to_sample_amplitudes_of_occupation.shape
        )
        average_amplitudes_of_occupation_sine_plus_cosine = np.zeros(
            ks_to_sample_amplitudes_of_occupation.shape, dtype=complex
        )

        average_variance_of_amplitudes_of_occupation_sine = np.zeros(
            ks_to_sample_amplitudes_of_occupation.shape
        )
        average_variance_of_amplitudes_of_occupation_cosine = np.zeros(
            ks_to_sample_amplitudes_of_occupation.shape
        )
        average_variance_of_amplitudes_of_occupation_sine_plus_cosine = np.zeros(
            ks_to_sample_amplitudes_of_occupation.shape, dtype=complex
        )

    # =======================================================================================
    # ====Define initial potential_energy_per_supercell======================================
    potential_energy_per_supercell = cluster_expansion.per_supercell() - (
        n_unitcells
        * composition_converter.param_composition(
            composition_calculator.mean_num_each_component(
                config_dof_values.occupation()
            )
        )
        @ mean_param_chem_pot
    )
    formation_energy_per_supercell = cluster_expansion.per_supercell()

    # =======================================================================================
    # ====Begin MC===========================================================================
    for n_pass in tqdm(
        range(num_passes), desc="Monte Carlo progress: ", file=sys.stdout
    ):

        # in each pass loop over number of ls
        for _ in range(convert.l_size()):

            # pick a random site
            rand_l = random_number_generator.random_int(convert.l_size() - 1)

            # get rand_l zcoord to get the parametric chemical potential to use
            # if b = 0 use the cart_coord z as is at b,i,j,k of rand_l
            # if b = 1 use the cart_coord of 0,i,j,k of rand_l
            bijk_at_randl = convert.l_to_bijk(rand_l).to_list()
            if bijk_at_randl[0] == 0:
                cart_coords = convert.l_to_cart(rand_l)
            else:
                bijk_at_randl_zeroed_b = casmxtal.IntegralSiteCoordinate.from_list(
                    [0, bijk_at_randl[1], bijk_at_randl[2], bijk_at_randl[3]]
                )
                cart_coords = convert.l_to_cart(
                    convert.bijk_to_l(bijk_at_randl_zeroed_b)
                )

            zcoord = cart_coords[2]

            chem_pot_at_zcoord = cosine_sine_chemical_potential(
                z_cart=zcoord,
                mean_chem_pot=mean_param_chem_pot,
                amplitude_cos=amplitude_cosine_of_param_chem_pot,
                amplitude_sin=amplitude_sine_of_param_chem_pot,
                lambda_k=wavelength_of_param_chem_pot_k,
            )

            # make exchange_chemical_potential with chem_pot_at_zcoord
            # this will be used to calculate the flip_dE
            exchange_chemical_potential = casmcomp.make_exchange_chemical_potential(
                param_chem_pot=chem_pot_at_zcoord,
                composition_converter=composition_converter,
            )

            curr_species_at_rand_l = config_dof_values.occupation()[rand_l]

            # do the swap and figure out flip_dE
            # if 0 flip to 1
            if curr_species_at_rand_l == 0:
                new_species_at_rand_l = 1
                occ_dE = cluster_expansion.occ_delta_value(
                    linear_site_index=rand_l, new_occ=new_species_at_rand_l
                )
                flip_dE = (
                    occ_dE
                    - exchange_chemical_potential[
                        new_species_at_rand_l, curr_species_at_rand_l
                    ]
                )
            else:  # if 1 flip to 0
                new_species_at_rand_l = 0
                occ_dE = cluster_expansion.occ_delta_value(
                    linear_site_index=rand_l, new_occ=new_species_at_rand_l
                )
                flip_dE = (
                    occ_dE
                    - exchange_chemical_potential[
                        new_species_at_rand_l, curr_species_at_rand_l
                    ]
                )

            # metropolis with flip_dE
            accept = casmmontemethods.metropolis_acceptance(
                delta_potential_energy=flip_dE,
                beta=beta,
                random_number_generator=random_number_generator,
            )

            # if accept update config_dof_values
            if accept:
                # update config_dof_values
                config_dof_values.set_occ(rand_l, new_species_at_rand_l)

                # update energies_per_supercell
                potential_energy_per_supercell += flip_dE
                formation_energy_per_supercell += occ_dE

                # update cluster_expansion with updated config_dof_values
                # might be redundant to set
                cluster_expansion.set(config_dof_values)

        # collect averages
        if n_pass >= equilibrium_passes:
            mol_comp = composition_calculator.mean_num_each_component(
                config_dof_values.occupation()
            )
            param_comp = composition_converter.param_composition(mol_comp)
            average_param_comp += param_comp
            average_occupation += config_dof_values.occupation()
            average_potential_energy_per_supercell += potential_energy_per_supercell
            average_formation_energy_per_supercell += formation_energy_per_supercell

            average_variance_of_param_comp += param_comp * param_comp

            ## sample amplitudes of occupation using Fourier transforms
            if sample_amplitudes_of_occupation:

                amplitudes_of_occupation_cosine = np.zeros(
                    ks_to_sample_amplitudes_of_occupation.shape
                )  # this is \sum_i cos(k r_i) p(r_i)

                amplitudes_of_occupation_sine = np.zeros(
                    ks_to_sample_amplitudes_of_occupation.shape
                )  # this is \sum_i sin(k r_i) p(r_i)

                amplitudes_of_occupation_sine_plus_cosine = np.zeros(
                    ks_to_sample_amplitudes_of_occupation.shape, dtype=complex
                )  # this is \sum_i exp(-2j k r_i) p(r_i)

                for l in range(convert.l_size()):
                    z_at_l = convert.l_to_cart(l)[2]
                    occ_value_at_l = config_dof_values.occupation()[l]

                    amplitudes_of_occupation_cosine += (
                        np.cos(
                            2 * np.pi * ks_to_sample_amplitudes_of_occupation * z_at_l
                        )
                        * occ_value_at_l
                    )
                    # this is \sum_i sin(k r_i) p(r_i)
                    amplitudes_of_occupation_sine += (
                        np.sin(
                            2 * np.pi * ks_to_sample_amplitudes_of_occupation * z_at_l
                        )
                        * occ_value_at_l
                    )
                    # this is \sum_i sin(k r_i) p(r_i)
                    amplitudes_of_occupation_sine_plus_cosine += (
                        np.exp(
                            -2j * np.pi * ks_to_sample_amplitudes_of_occupation * z_at_l
                        )
                        * occ_value_at_l
                    )

                ### get amplitudes ==========================================================
                average_amplitudes_of_occupation_cosine += (
                    amplitudes_of_occupation_cosine
                )
                average_amplitudes_of_occupation_sine += amplitudes_of_occupation_sine

                average_amplitudes_of_occupation_sine_plus_cosine += (
                    amplitudes_of_occupation_sine_plus_cosine
                )

                ### get variances ==========================================================
                average_variance_of_amplitudes_of_occupation_cosine += (
                    amplitudes_of_occupation_cosine * amplitudes_of_occupation_cosine
                )
                average_variance_of_amplitudes_of_occupation_sine += (
                    amplitudes_of_occupation_sine * amplitudes_of_occupation_sine
                )
                average_variance_of_amplitudes_of_occupation_sine_plus_cosine += (
                    amplitudes_of_occupation_sine_plus_cosine
                    * np.conjugate(amplitudes_of_occupation_sine_plus_cosine)
                )

    # =======================================================================================
    # ====Average out========================================================================
    average_param_comp = average_param_comp / (num_passes - equilibrium_passes)
    average_variance_of_param_comp = average_variance_of_param_comp / (
        num_passes - equilibrium_passes
    )
    average_variance_of_param_comp = average_variance_of_param_comp - (
        average_param_comp * average_param_comp
    )

    average_occupation = average_occupation / (num_passes - equilibrium_passes)

    average_potential_energy_per_supercell = average_potential_energy_per_supercell / (
        num_passes - equilibrium_passes
    )

    average_formation_energy_per_supercell = average_formation_energy_per_supercell / (
        num_passes - equilibrium_passes
    )

    if sample_amplitudes_of_occupation:
        average_amplitudes_of_occupation_cosine = (
            average_amplitudes_of_occupation_cosine / (num_passes - equilibrium_passes)
        )
        average_amplitudes_of_occupation_sine = (
            average_amplitudes_of_occupation_sine / (num_passes - equilibrium_passes)
        )
        average_amplitudes_of_occupation_sine_plus_cosine = (
            average_amplitudes_of_occupation_sine_plus_cosine
            / (num_passes - equilibrium_passes)
        )

        average_variance_of_amplitudes_of_occupation_cosine = (
            average_variance_of_amplitudes_of_occupation_cosine
            / (num_passes - equilibrium_passes)
        )
        average_variance_of_amplitudes_of_occupation_sine = (
            average_variance_of_amplitudes_of_occupation_sine
            / (num_passes - equilibrium_passes)
        )
        average_variance_of_amplitudes_of_occupation_sine_plus_cosine = (
            average_variance_of_amplitudes_of_occupation_sine_plus_cosine
            / (num_passes - equilibrium_passes)
        )

    # =======================================================================================
    # write out all the results==========================================================
    results = {}
    results["average_param_comp"] = average_param_comp.tolist()
    results["average_occupation"] = average_occupation.tolist()
    results["average_potential_energy"] = (
        average_potential_energy_per_supercell / n_unitcells
    )
    results["average_formation_energy"] = (
        average_formation_energy_per_supercell / n_unitcells
    )

    results["average_variance_of_param_comp"] = average_variance_of_param_comp.tolist()

    if sample_amplitudes_of_occupation:
        results["average_amplitudes_of_occupation_cosine"] = (
            average_amplitudes_of_occupation_cosine.tolist()
        )
        results["average_amplitudes_of_occupation_sine"] = (
            average_amplitudes_of_occupation_sine.tolist()
        )
        results["average_amplitudes_of_occupation_sine_plus_cosine"] = [
            (val.real, val.imag)
            for val in average_amplitudes_of_occupation_sine_plus_cosine
        ]

        results["average_variance_of_amplitudes_of_occupation_cosine"] = (
            average_variance_of_amplitudes_of_occupation_cosine.tolist()
        )
        results["average_variance_of_amplitudes_of_occupation_sine"] = (
            average_variance_of_amplitudes_of_occupation_sine.tolist()
        )
        results["average_variance_of_amplitudes_of_occupation_sine_plus_cosine"] = [
            (val.real, val.imag)
            for val in average_variance_of_amplitudes_of_occupation_sine_plus_cosine
        ]

    else:
        results["average_amplitudes_of_occupation_cosine"] = None
        results["average_amplitudes_of_occupation_sine"] = None
        results["average_amplitudes_of_occupation_sine_plus_cosine"] = None
        results["average_variance_of_amplitudes_of_occupation_cosine"] = None
        results["average_variance_of_amplitudes_of_occupation_sine"] = None
        results["average_variance_of_amplitudes_of_occupation_sine_plus_cosine"] = None

    with open(output_file_name, "w") as f:
        json.dump(results, f)

    return None


def main():
    parser = argparse.ArgumentParser(
        "Basic Monte Carlo implementation for Gradient Energy Coefficients",
    )
    subparser = parser.add_subparsers(dest="command")

    # run command
    run = subparser.add_parser(
        "run", help="Run the Monte Carlo with the provided inputs"
    )
    run.add_argument(
        "--input", "-i", type=str, required=True, help="Monte Carlo input files"
    )

    autoconfigure = subparser.add_parser(
        "autoconfigure", help="Configure the clexulators for subsequent Monte Carlo"
    )
    autoconfigure.add_argument(
        "--input", "-i", type=str, required=True, help="Monte Carlo input files"
    )

    args = parser.parse_args()

    if args.command == "run":
        with open(args.input, "r") as f:
            input = json.load(f)
        run_gradient_energy_coefficients_monte_carlo(input=input)

    if args.command == "autoconfigure":
        with open(args.input, "r") as f:
            input = json.load(f)
        run_gradient_energy_coefficients_monte_carlo(
            input=input, compile_clexulator_only=True
        )


if __name__ == "__main__":
    main()
