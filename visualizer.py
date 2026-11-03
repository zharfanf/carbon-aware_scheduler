import matplotlib.pyplot as plt
import csv

POLICY = [
    "FIFO",
    "Threshold",
    "Carbon-Min",
]

def line_plot(filename):
    
    with open(filename, "r") as csvfile:
        plots = csv.reader(csvfile, delimiter=",")
        for p in POLICY:
            x = []
            y = []
            csvfile.seek(0)
            for row in plots:
                if row[11] == "False" and row[2] == p:
                    x.append(float(row[9]))
                    y.append(float(row[10]))
            plt.plot(x, y, label=p)

        plt.xlabel("Delay")
        plt.ylabel("Emission")
        plt.grid(True, "both", "both")
        plt.show()

def cdf_plot(filename):
    fig, axs = plt.subplots(len(POLICY), constrained_layout=True)
    with open(filename, "r") as csvfile:
        data = csv.reader(csvfile, delimiter=",")
        for i in range(len(POLICY)):
            x = []
            csvfile.seek(0)
            for row in data:
                if row[11] == "False" and row[2] == POLICY[i]:
                    x.append(float(row[9]))
            axs[i].ecdf(x)
            axs[i].set_title(POLICY[i])

        fig.suptitle("Cumulative distributions")
        fig.set_size_inches(16, 9, True)
        # fig.tight_layout()
        for ax in axs:
            ax.grid(True)
            ax.set_xlabel("Delay")
            ax.set_ylabel("Probability of occurrence")
            ax.label_outer()
            ax.tick_params(axis='both', which='both', labelbottom=True)

        plt.show()

cdf_plot("results.csv")
line_plot("results.csv")