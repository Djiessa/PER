import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve, minimize
from runFiniteElementSimulation import finiteElementSimulation


# --- 1) paramètres par défaut pour le calibrage ---
filenames293 = ['2018.03.16_Mo_pur_DYN_C___1311_s-1_293_K__708_MH8_trait.txt',
             '2018.03.16_Mo_pur_DYN_C___1313_s-1_293_K__705_B5_trait.txt',
             '2018.03.16_Mo_pur_DYN_C___1314_s-1_293_K__707_MH7_trait.txt',
             '2018.03.16_Mo_pur_DYN_C___1328_s-1_293_K__706_B6_trait.txt']

filenames80 = ['2018.03.19_Mo_pur_DYN_C___1299_s-1_80_K__710_B7_trait.txt',
                '2018.03.19_Mo_pur_DYN_C___1308_s-1_80_K__712_MH9_trait.txt',
                '2018.03.19_Mo_pur_DYN_C___1347_s-1_80_K__713_MH10_trait.txt',
                '2018.03.19_Mo_pur_DYN_C___1394_s-1_80_K__711_B8_trait.txt']

filenames800 = ['2018.03.21_Mo_pur_DYN_C___1062_s-1_800_K__716_MH13_trait.txt']

filenames500 = ['2018.03.21_Mo_pur_DYN_C___951_s-1_500_K__714_MH11_trait.txt']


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
        Eps_longi,sigmaLongi,strainRate=self.computeFEnumData(params)    
        #superposed plot
        self.k+=1
        #if self.k%10==0:
        #    self.plot(Eps_longi,sigmaLongi,params)
        #compute the cost function
        costValue = self.compute_cost(Eps_longi,sigmaLongi)
        return costValue

    def plot(self,Eps_num, sigma_num,strainRate_num,params):
        dt_num=Eps_num/strainRate_num
        
        f, axes = plt.subplots(2, 2, figsize=(6, 10))
        # Strain-stress curves
        for i, (eps_exp, sig_exp,strainRate_exp,dt_exp) in enumerate(data, start=1):
            axes[0,0].plot(eps_exp, sig_exp, 'o', markersize=3, label=f'Data {i}')

        axes[0,0].plot(Eps_num,sigma_num, 'k-', lw=2, label='FE')
        axes[0,0].grid()
        axes[0,0].set_xlabel(r'$\varepsilon$')    
        axes[0,0].set_ylabel(r'$\sigma$ (Pa)')
        axes[0,0].ticklabel_format(style='sci', axis='both', scilimits=(0,0))
        axes[0,0].legend(loc="best")
        #
        # Strain rate curves
        for i, (eps_exp, sig_exp,strainRate_exp,dt_exp) in enumerate(data, start=1):
            axes[1,0].plot(eps_exp, strainRate_exp, 'o', markersize=3, label=f'Data {i}')

        axes[1,0].plot(Eps_num,strainRate_num, 'k-', lw=2, label='FE')
        axes[1,0].grid()
        axes[1,0].set_xlabel(r'$\varepsilon$')    
        axes[1,0].set_ylabel(r'$\dot{\varepsilon}$')
        axes[1,0].ticklabel_format(style='sci', axis='both', scilimits=(0,0))
        axes[1,0].legend(loc="best")
        # dt curves
        for i, (eps_exp, sig_exp,strainRate_exp,dt_exp) in enumerate(data, start=1):
            axes[0,1].plot(eps_exp, dt_exp, 'o', markersize=3, label=f'Data {i}')

        axes[0,1].plot(Eps_num,dt_num, 'k-', lw=2, label='FE')
        axes[0,1].grid()
        axes[0,1].set_xlabel(r'$\varepsilon$')    
        axes[0,1].set_ylabel(r'$\Delta t= \frac{\varepsilon}{\dot{\varepsilon}}$')
        axes[0,1].ticklabel_format(style='sci', axis='both', scilimits=(0,0))
        axes[0,1].legend(loc="best")        
        #
        f.suptitle('Fit of rate dependency law '+str(params))
        plt.tight_layout()
        plt.show()

    def plotExperimentalData(self):
        f, axes = plt.subplots(2, 2, figsize=(10, 10))
        # Strain-stress curves
        for i, (eps_exp, sig_exp,strainRate_exp,dt_exp) in enumerate(data, start=1):
            axes[0,0].plot(eps_exp, sig_exp, 'o', markersize=3, label=f'Data {i}')
            
        axes[0,0].grid()
        axes[0,0].set_xlabel(r'$\varepsilon$')    
        axes[0,0].set_ylabel(r'$\sigma$ (Pa)')
        axes[0,0].ticklabel_format(style='sci', axis='both', scilimits=(0,0))
        axes[0,0].legend(loc="best")
        # Strain rate curves
        for i, (eps_exp, sig_exp,strainRate_exp,dt_exp) in enumerate(data, start=1):
            axes[1,0].plot(eps_exp, strainRate_exp, 'o', markersize=3, label=f'Data {i}')
            
        axes[1,0].grid()
        axes[1,0].set_xlabel(r'$\varepsilon$')    
        axes[1,0].set_ylabel(r'$\dot{\varepsilon}$')
        axes[1,0].ticklabel_format(style='sci', axis='both', scilimits=(0,0))
        axes[1,0].legend(loc="best")
        # dt curves
        for i, (eps_exp, sig_exp,strainRate_exp,dt_exp) in enumerate(data, start=1):
            axes[0,1].plot(eps_exp, dt_exp, 'o', markersize=3, label=f'Data {i}')
            
        axes[0,1].grid()
        axes[0,1].set_xlabel(r'$\varepsilon$')    
        axes[0,1].set_ylabel(r'$\Delta t= \frac{\varepsilon}{\dot{\varepsilon}}$')
        axes[0,1].ticklabel_format(style='sci', axis='both', scilimits=(0,0))
        axes[0,1].legend(loc="best")        
        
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

        strainRate_num=npzfile['strainRate']
        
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
        Ent_avg =Entropy.mean(axis=(1,2))
        TQ_avg =TQCoef.mean(axis=(1,2))
        dPdt_avg = dPdt.mean(axis=(1,2))

        f, axes = plt.subplots(3, 3, figsize=(10, 10))
        ##Stress components
        #Experimental data
        dt_num=E22_avg/strainRate_num[1:]
        for i, (eps_exp, sig_exp,strainRate_exp,dt_exp) in enumerate(data, start=1):
            axes[0,0].plot(eps_exp, sig_exp, 'o', markersize=3, label=f'Data {i}')

        #FE num solutions
        axes[0,0].plot(E22_avg, S11_avg, 'r-',linewidth=1.5,label=r"$\sigma_{11}$"+" FE")
        axes[0,0].plot(E22_avg, S22_avg, 'k-',linewidth=1.5,label=r"$\sigma_{22}$"+" FE")
        axes[0,0].plot(E22_avg, S33_avg, 'b-',linewidth=1.5,label=r"$\sigma_{33}$"+" FE")
        axes[0,0].grid()
        axes[0,0].set_xlabel(r'$\epsilon_{22}$')    
        axes[0,0].set_ylabel('Stress components (Pa)')
        axes[0,0].ticklabel_format(style='sci', axis='both', scilimits=(0,0))
        axes[0,0].legend(loc="lower right")       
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
        ## Strain rate curves
        for i, (eps_exp, sig_exp,strainRate_exp,dt_exp) in enumerate(data, start=1):
            axes[1,1].plot(eps_exp, strainRate_exp, 'o', markersize=3, label=f'Data {i}')
        
        axes[1,1].plot(E22_avg,strainRate_num[1:],'k-', lw=2, label=r'$\varepsilon_{eq}$'+' FE')
        #Cumulated plastic strain rate
        axes[1,1].plot(E22_avg[1:], dPdt_avg[1:],'r', lw=1.5, label=r'$\dot{p}$'+" FE")
        axes[1,1].grid()
        axes[1,1].set_xlabel(r'$\epsilon_{22}$')    
        axes[1,1].set_ylabel("Strain rate "+r"$(s^{-1})$")
        axes[1,1].ticklabel_format(style='sci', axis='both', scilimits=(0,0))
        axes[1,1].legend(loc="best")
        #
        # dt curves
        for i, (eps_exp, sig_exp,strainRate_exp,dt_exp) in enumerate(data, start=1):
            axes[0,2].plot(eps_exp, dt_exp, 'o', markersize=3, label=f'Data {i}')

        axes[0,2].plot(E22_avg,dt_num, 'k-', lw=2, label='FE')
        axes[0,2].grid()
        axes[0,2].set_xlabel(r'$\varepsilon$')    
        axes[0,2].set_ylabel(r'$\Delta t= \frac{\varepsilon}{\dot{\varepsilon}}$')
        axes[0,2].ticklabel_format(style='sci', axis='both', scilimits=(0,0))
        axes[0,2].legend(loc="best")
        #StrainRate-Stress curves
        for i, (eps_exp, sig_exp,strainRate_exp,dt_exp) in enumerate(data, start=1):
            axes[1,2].plot(strainRate_exp, sig_exp, 'o', markersize=3, label=f'Data {i}')

        axes[1,2].plot(strainRate_num[1:],S22_avg, 'k-', lw=2, label='FE')
        axes[1,2].grid()
        axes[1,2].set_xlabel(r'$\dot{\varepsilon}$')    
        axes[1,2].set_ylabel(r'$\sigma$ (Pa)')
        axes[1,2].ticklabel_format(style='sci', axis='both', scilimits=(0,0))
        axes[1,2].legend(loc="best") 
        ##Entropy
        l6,=axes[2,0].plot(E22_avg, Ent_avg,'r-')
        l6.set_markersize(5.0);l6.set_linewidth(1.5)
        axes[2,0].grid()
        axes[2,0].set_xlabel(r'$\epsilon_{22}$')    
        axes[2,0].set_ylabel('Specific entropy ('+r'$J.K^{-1}.m^{-3}$'+')')
        axes[2,0].ticklabel_format(style='sci', axis='both', scilimits=(0,0))
        axes[2,0].legend([l6,],[r'$\eta$',])
        ##TQCoef
        l6,=axes[2,1].plot(E22_avg, TQ_avg,'r-')
        l6.set_markersize(5.0);l6.set_linewidth(1.5)
        axes[2,1].grid()
        axes[2,1].set_xlabel(r'$\epsilon_{22}$')    
        axes[2,1].set_ylabel('Taylor-Quinney coefficient')
        axes[2,1].ticklabel_format(style='sci', axis='both', scilimits=(0,0))
        axes[2,1].legend([l6,],[r'$\beta$',])
        #
        f.delaxes(axes[2,2])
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
        strainRate=FE.extractStrainRate(step_data)
        return Eps_longi,sigmaLongi,strainRate


    def computeLogarithmicStrain(self,F):
        #input data: deformation gradient component in longitudinal direction
        eps=np.log(F)
        return eps

    def compute_cost(self,Eps_num, sigma_num):
        cost= 0.0
        for (eps_expe, sig_expe,strainRate_expe,dt_expe), w in zip(self.data, self.weights):
            #Interpolation on the time mesh of experimental data, and computation of the error function
            sig_interp = np.interp(eps_expe,Eps_num, sigma_num)
            cost += w * np.sum((sig_interp - sig_expe)**2)

        return cost
    

def load_experimental_data(filenames):
    data = []
    for fname in filenames:
        eps_list, sig_list,strainRate_list,dt_list = [], [],[],[]
        with open(fname, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:
                    eps_list.append(float(parts[0]))
                    sig_list.append(float(parts[1]) * 1e6)  # MPa → Pa
                    strainRate_list.append(float(parts[2]))
                    dt_list.append(float(parts[0])/float(parts[2]))
        data.append((np.array(eps_list), np.array(sig_list), np.array(strainRate_list), np.array(dt_list)))
    return data



# Build a finite element simlation object
data_path="data/matrix.mat"
Lx, Ly = 2.5e-3,5.0e-3
nx, ny = 1,1
factor = 0.18
Ubar_total = Ly*factor
n_steps = 280
temperature=500.0 #K

YoungModuli400K=np.array([171.2784e9,178.2782e9,170.1396e9,162.2042e9]) #Pa
averageE400K=np.mean(YoungModuli400K)
YoungModulus293K=np.array([274.9833,282.6447,241.7249,236.5826])
averageE293K=np.mean(YoungModulus293K)

# Build an optimisation object, to identify parameters [sigma0, Q, b]
data = load_experimental_data(filenames500)
FE= finiteElementSimulation(data_path,data,Lx,Ly,nx,ny,Ubar_total,n_steps,temperature)
cost = MultiDataCost(data, weights,FE,averageE293K)

"""
res  = minimize(cost, x0, method='L-BFGS-B', bounds=bounds,
                options={'maxiter':500,'ftol':1e-6})

sigma0_opt, Q_opt, b_opt = res.x

print(f"Paramètres optimisés:\n sigma0 = {sigma0_opt:.2e} Pa\n Q = {Q_opt:.2e} Pa\n b = {b_opt:.3f}")

# Final numerical simulation and superposed plot
Eps_longi,sigmaLongi=cost.computeFEnumData(result.x) 
cost.plot(Eps_longi,sigmaLongi,result.x)
"""
Eps_longi,sigmaLongi,strainRate=cost.computeFEnumData(x0) 
#cost.plot(Eps_longi,sigmaLongi,strainRate,x0)
cost.plotCurves(x0)


