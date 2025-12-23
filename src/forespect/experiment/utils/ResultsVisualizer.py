from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


class ResultsVisualizer:

    def __init__(self, run_time_with_approach, run_time_wo_approach):
        # Results Collected from ResearchExperiment
        # Time records approach: [0.8234736919403076, 0.6752505302429199, 0.6372036933898926, 0.6244170665740967, 0.9322612285614014, 0.9586231708526611, 0.9841704368591309, 1.0462868213653564, 0.4869272708892822, 0.4630320072174072, 0.5177419185638428, 0.4218606948852539, 1.6383771896362305, 1.8231580257415771, 1.9053778648376465, 1.8858962059020996, 0.4369983673095703, 0.9951605796813965, 0.47167420387268066, 0.3883192539215088, 1.9038779735565186, 1.6737823486328125, 1.6893255710601807, 1.4896535873413086, 2.654592990875244, 2.6535298824310303, 2.8855369091033936, 2.0626320838928223, 0.02151179313659668, 0.01522970199584961, 0.001561880111694336, 0.015760183334350586, 9.528495788574219, 8.900744199752808, 9.058396577835083, 24.61180305480957]
        # Time records wo/approach: [0, 0, 0, 2.479407787322998, 0, 0, 0, 3.8700032234191895, 0, 0, 0.5069527626037598, 0.4929172992706299, 0, 0, 2.806718349456787, 2.179593086242676, 0, 0, 0, 0.8021116256713867, 0, 0, 1.7646467685699463, 1.6479947566986084, 0, 0, 0, 450.35777163505554, 0, 0, 0, 0.45327281951904297, 0, 0, 4452.77584862709, 8811.024769544601]
        # [2.479407787322998, 3.8700032234191895, 0.5069527626037598, 0.4929172992706299, 2.806718349456787, 2.179593086242676, 0.8021116256713867, 1.7646467685699463, 1.6479947566986084, 450.35777163505554, 0.45327281951904297, 4452.77584862709, 8811.024769544601]

        # After removing outliers
        if len(run_time_with_approach) == 0:
            run_time_with_approach = [
                0.8234736919403076,
                0.6752505302429199,
                0.6372036933898926,
                0.6244170665740967,
                0.9322612285614014,
                0.9586231708526611,
                0.9841704368591309,
                1.0462868213653564,
                0.4869272708892822,
                0.4630320072174072,
                0.5177419185638428,
                0.4218606948852539,
                1.6383771896362305,
                1.8231580257415771,
                1.9053778648376465,
                1.8858962059020996,
                0.4369983673095703,
                0.9951605796813965,
                0.47167420387268066,
                0.3883192539215088,
                1.9038779735565186,
                1.6737823486328125,
                1.6893255710601807,
                1.4896535873413086,
                2.654592990875244,
                2.6535298824310303,
                2.8855369091033936,
                2.0626320838928223,
                0.02151179313659668,
                0.01522970199584961,
                0.001561880111694336,
                0.015760183334350586,
            ]
        if len(run_time_wo_approach) == 0:
            run_time_wo_approach = [
                2.479407787322998,
                3.8700032234191895,
                0.5069527626037598,
                0.4929172992706299,
                2.806718349456787,
                2.179593086242676,
                0.8021116256713867,
                1.7646467685699463,
                1.6479947566986084,
                0.45327281951904297,
            ]

        self.run_time_with_approach = run_time_with_approach
        self.run_time_wo_approach = run_time_wo_approach

    def rq2_results_visualizer(self):
        df = pd.DataFrame(
            {
                "Value": np.concatenate(
                    [self.run_time_with_approach, self.run_time_wo_approach]
                ),
                "Category": ["Detection with Our Approach"]
                * len(self.run_time_with_approach)
                + ["Pipeline-Based Detection"] * len(self.run_time_wo_approach),
            }
        )

        # --- BOX PLOT ---
        plt.figure(figsize=(5, 4), dpi=300)
        sns.boxplot(
            x="Category",
            y="Value",
            data=df,
            width=0.5,
            palette="Set2",
            showfliers=False,
        )
        sns.stripplot(
            x="Category",
            y="Value",
            data=df,
            color="black",
            alpha=0.5,
            size=3,
            jitter=True,
        )

        plt.xlabel("")
        plt.ylabel("Value", fontsize=12)
        plt.xticks(fontsize=11)
        plt.yticks(fontsize=11)
        sns.despine()
        plt.tight_layout()
        plt.show()
        # artefact_boxplot_dir = Path("src/../documentation/artefacts/box_plot.png")
        # plt.savefig(artefact_boxplot_dir)

        # --- VIOLIN PLOT ---
        plt.figure(figsize=(5, 4), dpi=300)
        sns.violinplot(
            x="Category", y="Value", data=df, inner="box", palette="Set2", cut=0
        )
        sns.stripplot(
            x="Category",
            y="Value",
            data=df,
            color="black",
            alpha=0.5,
            size=3,
            jitter=True,
        )

        plt.xlabel("")
        plt.ylabel("Time (Seconds)", fontsize=12)
        plt.xticks(fontsize=11)
        plt.yticks(fontsize=11)
        sns.despine()
        plt.tight_layout()
        plt.show()
        artefact_violin_plot_dir = Path(
            "src/../documentation/artefacts/violin_plot.pdf"
        )
        plt.savefig(artefact_violin_plot_dir)


if __name__ == "__main__":
    visualizer = ResultsVisualizer([],[])
    visualizer.rq2_results_visualizer()