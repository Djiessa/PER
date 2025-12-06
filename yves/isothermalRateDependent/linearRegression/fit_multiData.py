import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve, minimize,curve_fit


# --- 1) paramètres par défaut pour le calibrage ---
filenamesQS = ['2018.02.12_Mo_QS_C___0.0005_s-1_293_K__Condition_dessai_2_MH3_trait.txt',
               '2018.02.12_Mo_QS_C___0.0005_s-1_293_K__Condition_dessai_2_MH4_trait.txt',
               '2018.02.13_Mo_QS_C___0.0005_s-1_293_K__Condition_dessai_4_B1_trait.txt',
               '2018.02.13_Mo_QS_C___0.0005_s-1_293_K__Condition_dessai_4_B2_trait.txt']

filenamesQS_2 = ['2018.02.12_Mo_QS_C___0.05_s-1_293_K__Condition_dessai_1_MH1_trait.txt',
             '2018.02.12_Mo_QS_C___0.05_s-1_293_K__Condition_dessai_1_MH2_trait.txt']

filenamesDyn =['2018.03.16_Mo_pur_DYN_C___1311_s-1_293_K__708_MH8_trait.txt',
             '2018.03.16_Mo_pur_DYN_C___1313_s-1_293_K__705_B5_trait.txt',
             '2018.03.16_Mo_pur_DYN_C___1314_s-1_293_K__707_MH7_trait.txt',
             '2018.03.16_Mo_pur_DYN_C___1328_s-1_293_K__706_B6_trait.txt']


# --- 2) définition des fonctions ---    
    
def load_experimental_dataQS(filenames):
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

        
def load_experimental_dataDyn(filenames):
    data = []
    for fname in filenames:
        eps_list, sig_list,strainRate_list = [], [],[]
        with open(fname, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:
                    eps_list.append(float(parts[0]))
                    sig_list.append(float(parts[1]) * 1e6)  # MPa → Pa
                    strainRate_list.append(float(parts[2]))
        data.append((np.array(eps_list), np.array(sig_list), np.array(strainRate_list)))
    return data

#Read experimental data
dataQS = load_experimental_dataQS(filenamesQS)
dataQS_2 = load_experimental_dataQS(filenamesQS_2)
dataDyn = load_experimental_dataDyn(filenamesDyn)

#Allocation and definition
FixedStrain=np.array([0.05,0.1,0.2])
strainRateQS=5.0e-4
refStrainRate = 5.0e-4
strainRateQS_2=5.0e-2

def f(x, a):
    return a*x

def computeStrainRateSensitivity(FixedStrain):
    sigma_ref = []
    sigma = []
    strainRate = []
    #Extract experimental data at given strain value
    for i, (eps_exp, sig_exp) in enumerate(dataQS, start=1):
        index=np.where(np.isclose(eps_exp,FixedStrain,atol=4e-05))[0]
        meanS=np.mean(sig_exp[index])     
        sigma_ref.append(meanS)
        #strainRate.append(strainRateQS)

    for i, (eps_exp, sig_exp) in enumerate(dataQS_2, start=1):
        index=np.where(np.isclose(eps_exp,FixedStrain,atol=6e-05))[0]
        meanS=np.mean(sig_exp[index])     
        sigma.append(meanS)
        strainRate.append(strainRateQS_2)

    for i, (eps_exp, sig_exp,strainRate_exp) in enumerate(dataDyn, start=1):
        index=np.where(np.isclose(eps_exp,FixedStrain,atol=1.0e-3))[0]
        meanS=np.mean(sig_exp[index])     
        sigma.append(meanS)
        strainRate.append(np.mean(strainRate_exp[index]))

    #Compute relative variation of stress
    sigma=np.insert(sigma,0,np.mean(sigma_ref))
    strainRate=np.insert(strainRate,0,strainRateQS)

    RelVarSigma=(sigma-np.mean(sigma_ref))/np.mean(sigma_ref)
    logdpdp0=np.log(strainRate/strainRateQS)
    return logdpdp0,RelVarSigma

logdpdp0=np.empty(len(FixedStrain),dtype=object)
RelVarSigma=np.empty(len(FixedStrain),dtype=object)
popt=np.zeros(len(FixedStrain))

for idd,strain in enumerate(FixedStrain):
    logdpdp0[idd],RelVarSigma[idd]=computeStrainRateSensitivity(strain)
    buf, pcov = curve_fit(f, logdpdp0[idd], RelVarSigma[idd])
    popt[idd]=buf[0]

#coef = np.polyfit(logdpdp0,RelVarSigma,1)
#poly1d_fn = np.poly1d(coef) 
#print("coef=",coef)
#plt.plot(logdpdp0, poly1d_fn(logdpdp0), 'k-',label="fit")
print("popt",popt)

fig, axes = plt.subplots(1, 1, figsize=(7, 7))
for idd,strain in enumerate(FixedStrain):
    axes.plot(logdpdp0[idd],RelVarSigma[idd],'o',label="expe, strain= "+str(strain))
    axes.plot(logdpdp0[idd], f(logdpdp0[idd],popt[idd]), '-',label="fit, strain= "+str(strain)+", C="+str(np.round(popt[idd],2)))
    
axes.grid()
axes.set_xlabel(r'$\ln\left(\frac{\dot{p}}{\dot{\varepsilon}_0}\right)$')
axes.set_ylabel(r'$\frac{\Delta \sigma}{\sigma}$')
plt.tight_layout()
axes.legend(loc="best")
plt.show()

