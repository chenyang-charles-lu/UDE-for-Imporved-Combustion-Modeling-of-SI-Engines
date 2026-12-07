import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

project_dir = Path(__file__).resolve().parent.parent
input_file = project_dir/"Mass"/f"m{sys.argv[1]}.TI{sys.argv[2]}RPM{sys.argv[3]}.txt"

data = np.loadtxt(
                  input_file,
                  delimiter = ",",
                  skiprows = 2
                 )
    
t = data[:,0]
mass = data[:,1]

plt.plot(t, mass)
plt.show()
