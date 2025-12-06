import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve, minimize
from runFiniteElementSimulation import finiteElementSimulation


# --- 1) paramètres par défaut pour le calibrage ---
filenames = ['2018.02.20_Mo_QS_C___0.0005_s-1_400_K__Condition_dessai_3_MH5_trait.txt',
             '2018.02.20_Mo_QS_C___0.0005_s-1_400_K__Condition_dessai_3_MH6_trait.txt',
             '2018.02.20_Mo_QS_C___0.0005_s-1_400_K__Condition_dessai_5_B3_trait.txt',
             '2018.02.20_Mo_QS_C___0.0005_s-1_400_K__Condition_dessai_5_B4_trait.txt']
weights   = [1.0, 1.0, 1.0, 1.0]
##[M TREF]
x0 = [0.53,293.0]
bounds    = [(0.2,5.0), (250.0,700.0)]

# --- 2) définition de la classe et des fonctions ---
class MultiDataCost:
    
    def __init__(self, data, weights,FE,E):
        self.data = data
        self.weights = weights
        self.E = E
        self.k=0
        self.FE = FE

    def __call__(self, params):
        #compute FE numerical data
        Eps_longi,sigmaLongi=self.computeFEnumData(params)    
        #superposed plot
        self.k+=1
        #if self.k%10==0:
        #    self.plot(Eps_longi,sigmaLongi,params)
        #compute the cost function
        costValue = self.compute_cost(Eps_longi,sigmaLongi)
        return costValue


    def plot(self,Eps_num, sigma_num,params):
        plt.figure(figsize=(10,6))
        # 4 courbes expérimentales
        for i, (eps_exp, sig_exp) in enumerate(data, start=1):
            plt.plot(eps_exp, sig_exp, 'o', markersize=3, label=f'Data {i}')
            
        plt.plot(Eps_num,sigma_num, 'k-', lw=2, label='FE')
        plt.xlabel(r'$\varepsilon$')
        plt.ylabel(r'$\sigma$ (Pa)')
        plt.legend()
        plt.grid(True)
        plt.title('Fit of exponential hardening law '+str(params))
        plt.tight_layout()
        plt.show()


    def plotCurves(self,params):
        """Post-traitement minimal :
          Trace 5 courbes globales (moyennes domaine) :
          * P22(F22)   : 1ère PK vs déformation F, utile en total Lagrangien
          * S22(E22)   : 2ème PK vs Green-Lagrange E (conjugués en Lagrangien)
          * σ22(F22)   : Cauchy (état actuel) vs F22 (lecture physique traction)
          * W(F22)     : énergie libre volumique (doit être ≥0, croissante)
          * P(F22)     : scalaire interne HYPLIB (p.ex. cumul plastique)
        """

        outfile="fem_variational_traction_results.npz"
        npzfile = np.load(outfile)

        F12=npzfile['F12'];
        F22=npzfile['F22'];
        S11=npzfile['S11'];S33=npzfile['S33']
        P22=npzfile['P22'];S22=npzfile['S22']
        Pscal=npzfile['P'];Wfree=npzfile['Wfree']
        Entropy=npzfile['Ent'];TQCoef=npzfile['TQCoef'];dPdt=npzfile['dPdt']

        #C22 = (F12**2 + F22**2); E22 = 0.5*(C22 - 1.0)
        E22=self.computeLogarithmicStrain(F22)
        E22_avg = E22.mean(axis=(1,2)); 
        P22_avg = P22.mean(axis=(1,2)); 
        S11_avg = S11.mean(axis=(1,2))  ; 
        S22_avg = S22.mean(axis=(1,2))  ; 
        S33_avg = S33.mean(axis=(1,2))  ; 
        W_avg = Wfree.mean(axis=(1,2))
        P_avg = Pscal.mean(axis=(1,2))
        Ent_avg = Entropy.mean(axis=(1,2))
        TQ_avg = TQCoef.mean(axis=(1,2))
        
        f, axes = plt.subplots(2, 3, figsize=(13, 9))
        ##Stress components
        #Experimental data
        for i, (eps_exp, sig_exp) in enumerate(data, start=1):
            axes[0,0].plot(eps_exp, sig_exp, 'o', markersize=3, label=f'Data {i}')

        #FE num solutions
        axes[0,0].plot(E22_avg, S11_avg, 'r-',linewidth=1.5,label=r"$\sigma_{11}$"+" FE")
        axes[0,0].plot(E22_avg, S22_avg, 'k-',linewidth=1.5,label=r"$\sigma_{22}$"+" FE")
        axes[0,0].plot(E22_avg, S33_avg, 'b-',linewidth=1.5,label=r"$\sigma_{33}$"+" FE")
        axes[0,0].grid()
        axes[0,0].set_xlabel(r'$\epsilon_{22}$')    
        axes[0,0].set_ylabel('Stress components (Pa)')
        axes[0,0].ticklabel_format(style='sci', axis='both', scilimits=(0,0))
        axes[0,0].legend(loc="best") 
        ##Energy density
        l5,=axes[0,1].plot(E22_avg, W_avg,'r-')
        l5.set_markersize(5.0);l5.set_linewidth(1.5)
        axes[0,1].grid()
        axes[0,1].set_xlabel(r'$\varepsilon_{22}$')    
        axes[0,1].set_ylabel('W (J.m'+r'$^{-3}$'+')')
        axes[0,1].ticklabel_format(style='sci', axis='both', scilimits=(0,0))
        axes[0,1].legend([l5,],['W('+r'$\epsilon_{22})$',])  
        ##Cumulated plastic strain
        l6,=axes[1,0].plot(E22_avg, P_avg,'r-')
        l6.set_markersize(5.0);l6.set_linewidth(1.5)
        axes[1,0].grid()
        axes[1,0].set_xlabel(r'$\epsilon_{22}$')    
        axes[1,0].set_ylabel("Cumulated plastic strain")
        axes[1,0].ticklabel_format(style='sci', axis='both', scilimits=(0,0))
        axes[1,0].legend([l6,],[r'$p(\epsilon_{22})$',]) 
        ##Entropy
        l6,=axes[1,1].plot(E22_avg, Ent_avg,'r-')
        l6.set_markersize(5.0);l6.set_linewidth(1.5)
        axes[1,1].grid()
        axes[1,1].set_xlabel(r'$\epsilon_{22}$')    
        axes[1,1].set_ylabel('Specific entropy ('+r'$J.K^{-1}.m^{-3}$'+')')
        axes[1,1].ticklabel_format(style='sci', axis='both', scilimits=(0,0))
        axes[1,1].legend([l6,],[r'$\eta$',])
        ##TQCoef
        l6,=axes[0,2].plot(E22_avg, TQ_avg,'r-')
        l6.set_markersize(5.0);l6.set_linewidth(1.5)
        axes[0,2].grid()
        axes[0,2].set_xlabel(r'$\epsilon_{22}$')    
        axes[0,2].set_ylabel('Taylor-Quinney coefficient')
        axes[0,2].ticklabel_format(style='sci', axis='both', scilimits=(0,0))
        axes[0,2].legend([l6,],[r'$\beta$',])
        #
        f.delaxes(axes[1,2])
        f.suptitle('Fit of temperature dependency. '+r"$(m,T_{ref})=$"+str(params))
        plt.tight_layout()
        repo="pictures/"
        plt.savefig(repo+'plot.png', dpi=500)
        plt.show()


    def computeFEnumData(self,params):
        #Step 1: write parameters in the matrix.mat text file
        FE.writeMatFile(params)
        FE.buildVariationalConstitutiveUpdate()
        #Step 2: run the FE numerical simulation with the right loading parameter
        step_data=FE.run()
        ##Save data
        FE.save(step_data)         
        #Step 3: extract data for comparison purpose
        sigmaLongi,F_longi=FE.extractNormalComponents(step_data)
        Eps_longi = self.computeLogarithmicStrain(F_longi)
        return Eps_longi,sigmaLongi

    def computeLogarithmicStrain(self,F):
        #input data: deformation gradient component in longitudinal direction
        eps=np.log(F)
        return eps

    def compute_cost(self,Eps_num, sigma_num):
        cost= 0.0
        for (eps_expe, sig_expe), w in zip(self.data, self.weights):
            #Interpolation on the time mesh of experimental data, and computation of the error function
            sig_interp = np.interp(eps_expe,Eps_num, sigma_num)
            cost += w * np.sum((sig_interp - sig_expe)**2)

        return cost
    

def load_experimental_data(filenames):
    data = []
    for fname in filenames:
        eps_list, sig_list = [], []
        with open(fname, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    eps_list.append(float(parts[0]))
                    sig_list.append(float(parts[1]) * 1e6)  # MPa → Pa
        data.append((np.array(eps_list), np.array(sig_list)))
    return data



# Build a finite element simlation object
data_path="data/matrix.mat"
Lx, Ly = 2.5e-3,5.0e-3
nx, ny = 1,1
factor = 0.24
Ubar_total = Ly*factor
n_steps = 240
temperature=400.0 #K

YoungModuli=np.array([171.2784e9,178.2782e9,170.1396e9,162.2042e9]) #Pa
averageE=np.mean(YoungModuli)

FE= finiteElementSimulation(data_path,Lx,Ly,nx,ny,Ubar_total,n_steps,temperature)


# Build an optimisation object, to identify parameters [sigma0, Q, b]
data = load_experimental_data(filenames)
cost = MultiDataCost(data, weights,FE,averageE)

"""
res  = minimize(cost, x0, method='L-BFGS-B', bounds=bounds,
                options={'maxiter':500,'ftol':1e-6})

sigma0_opt, Q_opt, b_opt = res.x

print(f"Paramètres optimisés:\n sigma0 = {sigma0_opt:.2e} Pa\n Q = {Q_opt:.2e} Pa\n b = {b_opt:.3f}")

# Final numerical simulation and superposed plot
Eps_longi,sigmaLongi=cost.computeFEnumData(result.x) 
cost.plot(Eps_longi,sigmaLongi,result.x)
"""
#Eps_longi,sigmaLongi=cost.computeFEnumData(x0) 
#cost.plot(Eps_longi,sigmaLongi,x0)
cost.plotCurves(x0)

