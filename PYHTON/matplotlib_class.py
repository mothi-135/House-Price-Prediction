#matplotlib

import matplotlib.pyplot as pplot
months = [1, 2, 3, 4, 5, 6]
rents = [15000, 15000, 16000, 16000, 17000, 18000]

pplot.plot(months, rents)

pplot.xlabel("Months")
pplot.ylabel("Rents")

pplot.title("Rents increase in 6 months")

pplot.show()