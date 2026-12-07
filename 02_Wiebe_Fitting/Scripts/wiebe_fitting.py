import csv
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from pathlib import Path


# === wiebe fitting ===

ti = float(sys.argv[1])
rpm = float(sys.argv[2])

project_dir = Path(__file__).resolve().parent.parent.parent
input_file = project_dir/"01_Data_Preprocessing"/"Catool_Results"/f"RESULTS_TI{sys.argv[1]}RPM{sys.argv[2]}.csv"

data = np.loadtxt(
       input_file,
       delimiter = ",",
       skiprows = 8
       )
theta = data[:,0]
volume = data[:,1]
mfb = data[:,3]
mfb = mfb/100

theta0 = -ti
a = np.log(10.0)

def wiebe(theta, theta0, theta90, m):
    z = np.maximum((theta-theta0)/theta90, 0.0)
    return -np.expm1(-a*z**m)
    
index90 = np.argmin(np.abs(mfb-0.9))
dtheta90_initial = theta[index90] - theta0
index50 = np.argmin(np.abs(mfb-0.5))
theta50_initial = theta[index50]
m_initial = (
             np.log(np.log(2.0)/np.log(10.0))
             /np.log((theta50_initial-theta0)/dtheta90_initial)
            )

#mfb_initial = wiebe(theta, theta0, dtheta90_initial, m_initial)
#plt.plot(theta, mfb)
#plt.plot(theta, mfb_initial)

#plt.show()

def objective(p, theta, mfb, theta0):
    dtheta90, m = p
    mfb_prediction = wiebe(theta, theta0, dtheta90, m)
    error = mfb-mfb_prediction
    return 0.5*np.sum(error**2)
    
p0 = np.array([dtheta90_initial, m_initial])

result = minimize(
                  objective,
                  p0,
                  args=(theta, mfb, theta0),
                  method="BFGS"
                  
                 )

dtheta90_fit, m_fit = result.x

mfb_fit = wiebe(theta, theta0, dtheta90_fit, m_fit)
print("dTheta90_Fit:", dtheta90_fit)
print("m_fit:", m_fit)
print("Success:", result.success)
print("Message:", result.message)
print("Iterations:", result.nit)
print("Function Evaluations:", result.nfev)

# === parameters for the convenience of identification ===

stroke = 0.077 #m
mean_piston_speed = 2*stroke*rpm/60 #m/s  #mean piston speed for the convenience of further work

mf_dir = project_dir/"02_Wiebe_Fitting"/"Mass"/f"mf.TI{sys.argv[1]}RPM{sys.argv[2]}.txt"
mO2_dir = project_dir/"02_Wiebe_Fitting"/"Mass"/f"mO2.TI{sys.argv[1]}RPM{sys.argv[2]}.txt"
mN2_dir = project_dir/"02_Wiebe_Fitting"/"Mass"/f"mN2.TI{sys.argv[1]}RPM{sys.argv[2]}.txt"
data_mf = np.loadtxt(
       mf_dir,
       delimiter = ",",
       skiprows = 2
       )
data_mO2 = np.loadtxt(
       mO2_dir,
       delimiter = ",",
       skiprows = 2
       )
data_mN2 = np.loadtxt(
       mN2_dir,
       delimiter = ",",
       skiprows = 2
       )
spark_timing = (360-ti)/(6*rpm)  #spark timing in second
       
index_f = np.argmin(np.abs(data_mf[:,0]-spark_timing))
mf = data_mf[:,1]
mf_spark_timing = mf[index_f] #mass of fuel at spark timing

index_O2 = np.argmin(np.abs(data_mO2[:,0]-spark_timing))
mO2 = data_mO2[:,1]
mO2_spark_timing = mO2[index_O2] #mass of O2 at spark timing

index_N2 = np.argmin(np.abs(data_mN2[:,0]-spark_timing))
mN2 = data_mN2[:,1]
mN2_spark_timing = mN2[index_N2] #mass of N2 at spark timing

index_v = np.argmin(np.abs(theta+ti))
volume_spark_timing = volume[index_v]
charge_density_spark_timing = 10**6*(mf_spark_timing+mO2_spark_timing+mN2_spark_timing)/volume_spark_timing #charge density at spark timing for the convenience of further work

# === csv output ===

output_file = project_dir/"02_Wiebe_Fitting"/"Results"/"Wiebe_Fitting_Results.csv"
write_header = (
                  not output_file.exists()
               )
with output_file.open("a", newline="",encoding="utf-8") as f:
    writer = csv.writer(f)
     
    if write_header:
        writer.writerow([
                     "Spark Timing[degCA BTDC]",
                     "Engine Speed[rpm]",
                     "Fitted Delta Theta90[degCA]",
                     "Fitted Shape Factor m",
                     "Average Piston Speed[m/s]",
                     "Charge Density at Spark Timing[kg/m^3]",
                        ])
                        
    writer.writerow([
                    sys.argv[1],
                    sys.argv[2],
                    dtheta90_fit,
                    m_fit,
                    mean_piston_speed,
                    charge_density_spark_timing
                    ])
                    
# === plot mfb and fitted mfb ===

plt.plot(theta, mfb)
plt.plot(theta, mfb_fit)
plt.show()



