from cProfile import label

import pandas as pd
from matplotlib import pyplot as plt


class OptimizationVitals:
    def __init__(self, name, greed_rate):
        self.__name = name
        self.__optimal_hit_freq = 0
        self.__greed_rate = greed_rate
        self.__cumulative_reward_sum = 0

    @property
    def name(self):
        return self.__name

    @property
    def optimal_hit_rate(self):
        return self.__optimal_hit_freq

    @property
    def greed_rate(self):
        return self.__greed_rate

    @property
    def cumulative_reward_sum(self):
        return self.__cumulative_reward_sum

    @name.setter
    def name(self, name):
        self.__name = name

    @optimal_hit_rate.setter
    def optimal_hit_rate(self, new_value):
        self.__optimal_hit_freq = new_value

    @greed_rate.setter
    def greed_rate(self, new_value):
        self.__greed_rate = new_value

    @cumulative_reward_sum.setter
    def cumulative_reward_sum(self, new_value):
        self.__cumulative_reward_sum = new_value

    def optimal_hit_percentage(self, n):
        return (self.__optimal_hit_freq / n) * 100

    def mean_reward(self, n):
        return self.__cumulative_reward_sum / n

class OptimizationVitalsVisualizer:
    def __init__(self, diagnostics_datas):
        self.__diagnostics_datas = diagnostics_datas
        self.__colors = ["blue","green","red"]
        self.__sample_avg = {}
        self.__constant_alpha = {}

        for result in self.__diagnostics_datas:
            eps = result["epsilon"]
            if result["method"] == "sample_average_trial":
                self.__sample_avg[eps] = result
            else:
                self.__constant_alpha[eps] = result

    def plot_results(self):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 5))

        for trial in range(0, 7,3):
            sample_avg_trial = trial
            constant_alpha_trial = trial + 1
            constant_alpha_optimist_trial = trial + 2
            color_designation = int(sample_avg_trial / 3)

            ax1.plot(self.__diagnostics_datas[sample_avg_trial]["avg_reward"],
                     color=self.__colors[color_designation],
                     linestyle="-",
                     label=f" epsilon = {self.__diagnostics_datas[sample_avg_trial]["epsilon"]} (sample avg)")
            ax2.plot(self.__diagnostics_datas[sample_avg_trial]["avg_optimal"],
                     color=self.__colors[color_designation],
                     linestyle="-")

            ax1.plot(self.__diagnostics_datas[constant_alpha_trial]["avg_reward"],
                     color=self.__colors[color_designation],
                     linestyle="--",
                     label=f" epsilon = {self.__diagnostics_datas[sample_avg_trial]["epsilon"]} (constant alp)")
            ax2.plot(self.__diagnostics_datas[constant_alpha_trial]["avg_optimal"],
                     color=self.__colors[color_designation],
                     linestyle="--")

            ax1.plot(self.__diagnostics_datas[constant_alpha_optimist_trial]["avg_reward"],
                     color=self.__colors[color_designation],
                     linestyle="-.",
                     label=f" epsilon = {self.__diagnostics_datas[constant_alpha_optimist_trial]["epsilon"]} (constant alp optimistic)")

            ax2.plot(self.__diagnostics_datas[constant_alpha_optimist_trial]["avg_optimal"],
                     color=self.__colors[color_designation],
                     linestyle="-.")

        ax1.set_xlabel('Steps')
        ax1.set_ylabel('Average Reward')
        ax1.set_title('Average Reward vs. Steps')
        ax1.legend()
        ax1.grid(True, linestyle=':', alpha=0.7)

        ax2.set_xlabel('Steps')
        ax2.set_ylabel('% Optimal Action')
        ax2.set_title('% Optimal Action vs. Steps')
        ax2.set_ylim(0, 1)
        ax2.grid(True, linestyle=':', alpha=0.7)

        plt.tight_layout()
        plt.savefig("results/Exercise_2_5_and_2_11/bandit_exercise_2_5_and_2_11.png", dpi=300, bbox_inches='tight')
        plt.show()

    def __str__(self):
        return str(self.__diagnostics_datas)