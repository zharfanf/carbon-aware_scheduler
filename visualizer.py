import matplotlib.pyplot as plt
import csv

POLICY = [
    "FIFO",
    "Threshold",
    "Carbon-Min",
]

def bar_plot(filename):
    with open(filename, "r") as csvfile:
        plots = csv.reader(csvfile, delimiter=",")
        all_data = []
        for p in POLICY:
            sum = 0.0
            csvfile.seek(0)
            for row in plots:
                if row[11] == "False" and row[2] == p:
                    sum += float(row[10])
            all_data.append(sum)
        plt.bar(POLICY, all_data)
        plt.ylabel("Total Emission (g CO2)")
        plt.title("Total Emissions Per Policy")
        plt.show()

def box_plot(filename):
    with open(filename, "r") as csvfile:
        plots = csv.reader(csvfile, delimiter=",")
        all_data = []
        for p in POLICY:
            temp = []
            csvfile.seek(0)
            for row in plots:
                if row[11] == "False" and row[2] == p:
                    temp.append(float(row[10]))
            all_data.append(temp.copy())
        plt.boxplot(all_data, tick_labels=POLICY)
        plt.ylabel("Emission (g CO2)")
        plt.title("Per Job Emissions By Policy")
        plt.show()

def cdf_plot(filename):
    with open(filename, "r") as csvfile:
        data = csv.reader(csvfile, delimiter=",")
        for i in range(len(POLICY)):
            x = []
            csvfile.seek(0)
            for row in data:
                if row[11] == "False" and row[2] == POLICY[i]:
                    x.append(float(row[9]))
            if i % 2 != 0:
                plt.ecdf(x, label=POLICY[i])
            else:
                plt.ecdf(x, label=POLICY[i], linestyle=":", linewidth=3)
        plt.title("Cumulative distributions")
        plt.legend(title="Policies: ")
        plt.xlabel("Delay")
        plt.ylabel("Probability of occurrence")
        plt.show()

cdf_plot("results.csv")
box_plot("results.csv")
bar_plot("results.csv")