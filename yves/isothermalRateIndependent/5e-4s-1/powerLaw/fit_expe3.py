import numpy as np
from scipy.optimize import fsolve, minimize
from matplotlib import pyplot as plt
from runFiniteElementSimulation import finiteElementSimulation


# Lecture des donnees
epsilon, sigma = [], []
with open('3.txt', 'r') as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 2:
            epsilon.append(float(parts[0]))
            sigma.append(float(parts[1]))

eps_expe = np.array(epsilon)
sig_expe = np.array(sigma) * 1.0e6  # Pa


class PowHardeningCostFunction:
    
    def __init__(self, FE,eps_expe, sig_expe):
        self.FE = FE
        self.eps_expe = eps_expe
        self.sig_expe = sig_expe
        self.E = 274.98e9  # Module de Young (Pa)
        self.k=0

    def __call__(self, params):
        #compute FE numerical data
        Eps_longi,sigmaLongi=self.computeFEnumData(params)    
        #superposed plot
        self.k+=1
        if self.k%10==0:
            self.plot(Eps_longi,sigmaLongi,params)
        #compute the cost function
        costValue = self.compute_cost(Eps_longi,sigmaLongi)
        return costValue

    def plot(self,Eps_num, sigma_num,params):
        plt.figure(figsize=(8,5))
        plt.plot(self.eps_expe, self.sig_expe, 'ko', markersize=4, label='Experimental')
        plt.plot(Eps_num,sigma_num, 'r-', lw=2, label='FE')
        plt.xlabel(r'$\varepsilon$')
        plt.ylabel(r'$\sigma$ (Pa)')
        plt.legend()
        plt.grid(True)
        plt.title('Fit of power hardening law '+str(params))
        plt.show()

    def computeFEnumData(self,params):
        #Step 1: write parameters in the matrix.mat text file
        FE.writeMatFile(params)
        FE.buildVariationalConstitutiveUpdate()
        #Step 2: run the FE numerical simulation with the right loading parameter
        step_data=FE.run()
        #Step 3: extract data for comparison purpose
        sigmaLongi,F_longi=FE.extractNormalComponents(step_data)
        Eps_longi = self.computeLogarithmicStrain(F_longi)
        return Eps_longi,sigmaLongi

    def computeLogarithmicStrain(self,F):
        #input data: deformation gradient component in longitudinal direction
        eps=np.log(F)
        return eps

    def compute_cost(self,Eps_num, sigma_num):
        #Interpolation on the time mesh of experimental data, and computation of the error function
        sig_interp = np.interp(self.eps_expe,Eps_num, sigma_num)
        return np.sum((sig_interp - self.sig_expe)**2)

    
# Build a finite element simlation object
data_path="data/matrix.mat"
Lx, Ly = 2.5e-3,5.0e-3
nx, ny = 1,1
factor = 0.24
Ubar_total = Ly*factor
n_steps = 240

FE= finiteElementSimulation(data_path,Lx,Ly,nx,ny,Ubar_total,n_steps)

# Build an optimisation object, to identify parameters [sigma0, Q, b]
cost = PowHardeningCostFunction(FE,eps_expe, sig_expe)

x0 = [2.0e8,900.0e6,0.45]  # Paramètres initiaux
bounds = [(100.0e6, 400.0e6), (40e6, 800.0e6), (0.5, 1.0)]
"""
result = minimize(
    cost,
    x0,
    method='L-BFGS-B',
    bounds=bounds,
    options={'maxiter': 500, 'ftol':1e-6}
)

sigma0_opt, Q_opt, N_opt = result.x
print(f"Paramètres optimisés:\n sigma0 = {sigma0_opt:.2e} Pa\n Q = {Q_opt:.2e} Pa\n b = {N_opt:.3f}")

# Final numerical simulation and superposed plot
Eps_longi,sigmaLongi=cost.computeFEnumData(result.x) 
cost.plot(Eps_longi,sigmaLongi,result.x)
"""
Eps_longi,sigmaLongi=cost.computeFEnumData(x0) 
cost.plot(Eps_longi,sigmaLongi,x0)


