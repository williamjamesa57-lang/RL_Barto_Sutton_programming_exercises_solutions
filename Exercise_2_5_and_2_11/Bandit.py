from encodings.punycode import selective_find

import numpy as np

import OptimizationVitals as ov

class OverRunDiagnostics:
    def __init__(self, ):
        self.__over_run_optimal_hit_rate = 0.0
        self.__over_run_reward_sum = 0.0

    @property
    def over_run_optimal_hit_rate(self):
        return self.__over_run_optimal_hit_rate

    @property
    def over_run_reward_sum(self):
        return self.__over_run_reward_sum

    @over_run_optimal_hit_rate.setter
    def over_run_optimal_hit_rate(self, value):
        self.__over_run_optimal_hit_rate = value

    @over_run_reward_sum.setter
    def over_run_reward_sum(self, value):
        self.__over_run_reward_sum = value

    def over_run_optimal_mean(self,runs, steps):
        return self.__over_run_optimal_hit_rate / (runs * steps)

    def over_run_reward_mean(self,runs, steps):
        return self.__over_run_reward_sum / (runs * steps)

class Bandit:
    def __init__(self, k, epsilon, alpha, runs=2000, steps=10000, is_stationary=True, is_alpha_n=True, methodology_name="sample_average",initial_q=0):
        self.__initial_q = initial_q
        self.__k = k
        self.__epsilon = epsilon
        self.__alpha = alpha
        self.__is_stationary = is_stationary
        self.__steps = steps
        self.__is_alpha_n = is_alpha_n
        self.__runs = runs
        self.__over_run_diagnostics = OverRunDiagnostics()
        self.__methodology_name = methodology_name

        self.__true_values = np.random.normal(loc=0,scale=1,size=k)
        self.__Q_values = np.full(self.__k, self.__initial_q, dtype=np.float64)
        self.__Q_action_counts = np.zeros(k, dtype=np.int32)
        self.__optimal_index = 0

        self.__diagnostics = ov.OptimizationVitals(methodology_name, 0.0)
        self.__rng = np.random.default_rng()

    def pre_action(self, epsilon):
        self.__diagnostics.greed_rate = epsilon
        max_q_i = np.argmax(self.__Q_values)

        if self.__rng.random() < epsilon:
            selection = self.__rng.integers(self.__k)
        else:
            selection = max_q_i

        r_n = self.__rng.normal(loc=self.__true_values[selection], scale=1)
        q_n = self.__Q_values[selection]

        return {"A" : selection, "R_n" : r_n, "Q_n" : q_n}

    def post_action(self, prerequisites):
        vital_params = prerequisites
        action = prerequisites["A"]
        true_reward = prerequisites["R_n"]
        old_q = prerequisites["Q_n"]

        self.__Q_action_counts[action] += 1
        n = self.__Q_action_counts[action]
        new_q = self.value_function_step_size(
            post_reward=true_reward,
            pre_reward=old_q,
            is_alpha_n=self.__is_alpha_n,
            n=n
        )

        self.__Q_values[action] = new_q

        is_optimal = (action == self.__optimal_index)
        if is_optimal:
            self.__diagnostics.optimal_hit_rate  = self.__diagnostics.optimal_hit_rate + 1
        self.__diagnostics.cumulative_reward_sum = self.__diagnostics.cumulative_reward_sum + true_reward

        return {"R_n" : true_reward, "opt?" : int(is_optimal)}


    def value_function_step_size(self, post_reward, pre_reward, is_alpha_n=True, n=1):
        if is_alpha_n:
            q_value = pre_reward + (1 / n) * (post_reward - pre_reward)
        else:
            q_value = pre_reward + self.__alpha * (post_reward - pre_reward)

        return q_value

    def pre_run_protocol(self):
        self.__true_values = self.__rng.normal(loc=0, scale=1, size=self.__k)
        self.__optimal_index = np.argmax(self.__true_values)
        self.__Q_values.fill(self.__initial_q)
        self.__Q_action_counts.fill(0)

        self.__diagnostics.optimal_hit_rate = 0
        self.__diagnostics.cumulative_reward_sum = 0

    def post_step_protocol(self, current_step):
        presentation = {
            "optimal_%": self.__diagnostics.optimal_hit_percentage(n=current_step),
            "q_final": self.__Q_values,
            "reward_average": self.__diagnostics.mean_reward(n=current_step)
        }

        self.__over_run_diagnostics.over_run_optimal_hit_rate = self.__over_run_diagnostics.over_run_optimal_hit_rate + self.__diagnostics.optimal_hit_rate
        self.__over_run_diagnostics.over_run_reward_sum = self.__over_run_diagnostics.over_run_reward_sum + self.__diagnostics.cumulative_reward_sum

        return presentation

    def post_run_protocol(self):
        presentation = {
            "optimal_or_%": self.__over_run_diagnostics.over_run_optimal_mean(runs=self.__runs, steps=self.__steps),
            "reward_or_average": self.__over_run_diagnostics.over_run_reward_mean(runs=self.__runs, steps=self.__steps),
        }
        self.__over_run_diagnostics.over_run_optimal_hit_rate = 0.0
        self.__over_run_diagnostics.over_run_reward_sum = 0.0
        self.__diagnostics.optimal_hit_rate = 0
        self.__diagnostics.cumulative_reward_sum = 0

        return presentation

    def conduct_trial(self):
        total_reward = np.zeros(self.__steps)
        total_optimal = np.zeros(self.__steps)

        for run in range(self.__runs):
            self.pre_run_protocol()

            for step in range(self.__steps):
                specimen = self.post_action(prerequisites=self.pre_action(epsilon=self.__epsilon))
                total_reward[step] = total_reward[step] + specimen["R_n"]
                total_optimal[step] = total_optimal[step] + specimen["opt?"]

        avg_reward = total_reward / self.__runs
        avg_optimal = total_optimal / self.__runs
        post_run_diagnostics = self.post_run_protocol()

        run_specimen_tape ={
            "epsilon" : self.__epsilon,
            "method" : self.__methodology_name,
            "run_diagnostics" : post_run_diagnostics,
            "avg_reward" : avg_reward,
            "avg_optimal" : avg_optimal
        }

        return run_specimen_tape