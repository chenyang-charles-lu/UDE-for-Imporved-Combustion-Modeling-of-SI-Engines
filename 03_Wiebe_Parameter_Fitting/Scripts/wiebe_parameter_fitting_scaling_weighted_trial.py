import csv
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from pathlib import Path

project_dir = Path(__file__).resolve().parent.parent.parent
input_file_training = project_dir/"03_Wiebe_Parameter_Fitting"/"Dataset"/"Version4"/"training.csv"
input_file_testing = project_dir/"03_Wiebe_Parameter_Fitting"/"Dataset"/"Version4"/"testing.csv"

data = np.loadtxt(
                   input_file_training,
                   delimiter = ",",
                   skiprows = 1
                 )
                 
data_testing = np.loadtxt(
                   input_file_testing,
                   delimiter = ",",
                   skiprows = 1
                 )
                 
SA = data[:,0]  #Spark Timing[degCA BTDC]
RPM = data[:,1]  #Engine Speed[rpm]
dTheta90 = data[:,2]  #[degCA]
m = data[:,3]  #Shape Factor
SP = data[:,4]  #Average Piston Speed[m/s]
rhoST = data[:,5]  #Charge Density at Spark Timing[kg/m^3]

SA_testing = data_testing[:,0]  #Spark Timing[degCA BTDC]
RPM_testing = data_testing[:,1]  #Engine Speed[rpm]
dTheta90_testing = data_testing[:,2]  #[degCA]
m_testing = data_testing[:,3]  #Shape Factor
SP_testing = data_testing[:,4]  #Average Piston Speed[m/s]
rhoST_testing = data_testing[:,5]  #Charge Density at Spark Timing[kg/m^3]

def deltaTheta90(rhoST, SP, SA, A, b, C, D, E, x):
    return (A*rhoST**b)*(1-C/np.sqrt(SP))*(1+D*SA+E*SA**2)*(1+x*((SP-11.55)/11.55))
    
def shape_factor(SP, SA, F, g, h):
    return F*((1/np.sqrt(SP))**g)*(1/(1+np.sqrt(SA)))**h
    
def objective(z, rhoST, SP, SA, dTheta90):
    A, b, C, D, E, x = scale*z
    dTheta90_prediction = deltaTheta90(rhoST, SP, SA, A, b, C, D, E, x)
    relative_error = (dTheta90_prediction - dTheta90)/dTheta90
    return 0.5*(np.sum(relative_error**2))
    
def objective_m(q, SP, SA, m):
    F, g, h = q
    m_prediction = shape_factor(SP, SA, F, g, h)
    relative_error_m = (m_prediction - m)/m
    return 0.5*(np.sum((relative_error_m)**2))
    
scale = np.array([100, 0.1, 1.0, 0.01, 0.0001, 1])
p0 = np.array([178, -0.34, 1.164, -0.0263, 0.00033, 0])
q0 = np.array([3.46, 0.45, -0.35])
z0 = p0/scale

result = minimize(
                    objective,
                    z0,
                    args=(rhoST, SP, SA, dTheta90),
                    method="BFGS"
                 )
                 
result_m = minimize(
                    objective_m,
                    q0,
                    args=(SP, SA, m),
                    method="BFGS"
                 )
                 
A_Fit, b_Fit, C_Fit, D_Fit, E_Fit, x_Fit = scale*result.x
F_Fit, g_Fit, h_Fit =result_m.x

dTheta90_prediction = deltaTheta90(rhoST_testing, SP_testing, SA_testing, A_Fit, b_Fit, C_Fit, D_Fit, E_Fit, x_Fit)
m_prediction = shape_factor(SP_testing, SA_testing, F_Fit, g_Fit, h_Fit)

output_file = project_dir/"03_Wiebe_Parameter_Fitting"/"Dataset"/"Version4"/"Result_Scaling_Weighted_Trial.csv"
output = np.column_stack((
                   SA_testing,
                   RPM_testing,
                   dTheta90_prediction,
                   dTheta90_testing,
                   m_prediction,
                   m_testing
                   ))
np.savetxt(
           output_file,
           output,
           delimiter = ",",
           header = "SA, RPM, dTheta90_prediction, dTheta90_testing, m_prediction, m_testing",
           comments = "",
           fmt = "%.6f"
          )
                        

print("A_Fit:", A_Fit)
print("b_Fit:", b_Fit)
print("C_Fit:", C_Fit)
print("D_Fit:", D_Fit)
print("E_Fit:", E_Fit)
print("x_Fit:", x_Fit)
print("F_Fit:", F_Fit)
print("g_Fit:", g_Fit)
print("h_Fit:", h_Fit)
print("Success_dTheta90:", result.success)
print("Success_m:", result_m.success)
print("Message_dTheta90:", result.message)
print("Message_m:", result_m.message)
print("Iterations_dTheta90:", result.nit)
print("Iterations_m:", result_m.nit)
print("Function Evaluations_dTheta90:", result.nfev)
print("Function Evaluations_m:", result_m.nfev)
