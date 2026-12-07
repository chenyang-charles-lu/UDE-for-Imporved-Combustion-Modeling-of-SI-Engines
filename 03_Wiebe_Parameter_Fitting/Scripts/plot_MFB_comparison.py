import csv
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ti = float(sys.argv[1])
rpm = float(sys.argv[2])

project_dir = Path(__file__).resolve().parent.parent
input_file = project_dir/"Dataset"/"Version4"/"Result_Scaling_Weighted.csv"
data = np.loadtxt(
                  input_file,
                  delimiter = ",",
                  skiprows = 1
                 )
                 
SA = data[:,0]
RPM = data[:,1]
dTheta90_prediction = data[:,2]
dTheta90_testing = data[:,3]
m_prediction = data[:,4]
m_testing = data[:,5]

index = np.where(
                   (SA==ti)&(RPM==rpm)
                )[0]
                
dTheta90_prediction_plot = dTheta90_prediction[index]
dTheta90_testing_plot = dTheta90_testing[index]
m_prediction_plot = m_prediction[index]
m_testing_plot = m_testing[index]

a = np.log(10.0)
def wiebe(theta, theta0, theta90, m):
    z = np.maximum((theta-theta0)/theta90, 0.0)
    return -np.expm1(-a*z**m)
    
theta = np.linspace(-180, 180, 3601)
    
mfb_prediction = wiebe(theta, ti, dTheta90_prediction_plot[0], m_prediction_plot[0])
mfb_testing = wiebe(theta, ti, dTheta90_testing_plot[0], m_testing_plot[0])

mask = (
        (theta>=-ti-10)&
        (theta<=180)
        )
        
index_prediction_CA50 = np.argmin(
                                   np.abs(mfb_prediction-0.5)
                                 )
index_testing_CA50 = np.argmin(
                                   np.abs(mfb_testing-0.5)
                                 )
CA50_prediction = theta[index_prediction_CA50]
CA50_testing = theta[index_testing_CA50]
                                 
        
print("CA50 prediction:", CA50_prediction)
print("CA50 testing:", CA50_testing)
plt.plot(theta[mask], mfb_prediction[mask], color="blue", linewidth=1.5)
plt.plot(theta[mask], mfb_testing[mask], color="red", linewidth=1.5)
plt.show()
