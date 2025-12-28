import Bandit as bd
import OptimizationVitals

if __name__ == "__main__":
    runs = 2000
    steps = 10000
    sample_average_method = "sample_average_trial"
    constant_alpha_method = "constant_alpha_trial"
    constant_alpha_optimist_method = "constant_alpha_optimist_trial"

    tape_archive = []

    for epsilon in [0,0.01,0.1]:
        sample_average_trial = bd.Bandit(k=10,
                                         epsilon=epsilon,
                                         alpha=0,
                                         runs=runs,
                                         steps=steps,
                                         is_stationary=True,
                                         is_alpha_n=True,
                                         methodology_name=sample_average_method,
                                         initial_q=0)
        constant_alpha_trial = bd.Bandit(k=10,
                                         epsilon=epsilon,
                                         alpha=0.1,
                                         runs=runs,
                                         steps=steps,
                                         is_stationary=True,
                                         is_alpha_n=False,
                                         methodology_name=constant_alpha_method,
                                         initial_q=0)
        constant_alpha_optimist_method = bd.Bandit(k=10,
                                                   epsilon=epsilon,
                                                   alpha=0.1,
                                                   runs=runs,
                                                   steps=steps,
                                                   is_stationary=True,
                                                   is_alpha_n=False,
                                                   methodology_name=constant_alpha_optimist_method,
                                                   initial_q=5)

        tape_archive.append(sample_average_trial.conduct_trial())
        tape_archive.append(constant_alpha_trial.conduct_trial())
        tape_archive.append(constant_alpha_optimist_method.conduct_trial())

    visualizer = OptimizationVitals.OptimizationVitalsVisualizer(tape_archive)
    visualizer.plot_results()