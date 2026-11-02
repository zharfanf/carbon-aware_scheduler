import matplotlib.pyplot as plt
import csv

POLICY = [
    "FIFO",
    "Threshold",
    "Carbon-Min",
]

with open("results.csv", "r") as csvfile:
    plots = csv.reader(csvfile, delimiter=",")
    for p in POLICY:
        x = []
        y = []
        csvfile.seek(0)
        for row in plots:
            if row[11] == "False" and row[2] == p:
                x.append(float(row[9]))
                y.append(float(row[10]))
        plt.scatter(x, y, color="g")
        plt.xlabel("Delay")
        plt.ylabel("Emission")
        plt.title(p)
        plt.grid(True, "both", "both")
        plt.show()

