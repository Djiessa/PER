import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve, minimize,curve_fit
import matplotlib.colors as mcolors

# --- 1) paramètres par défaut pour le calibrage ---
filenamesQS293 = ['2018.02.12_Mo_QS_C___0.0005_s-1_293_K__Condition_dessai_2_MH3_trait.txt',
               '2018.02.12_Mo_QS_C___0.0005_s-1_293_K__Condition_dessai_2_MH4_trait.txt',
               '2018.02.13_Mo_QS_C___0.0005_s-1_293_K__Condition_dessai_4_B1_trait.txt',
               '2018.02.13_Mo_QS_C___0.0005_s-1_293_K__Condition_dessai_4_B2_trait.txt']

filenamesQS400 = ['2018.02.20_Mo_QS_C___0.0005_s-1_400_K__Condition_dessai_3_MH5_trait.txt',
                  '2018.02.20_Mo_QS_C___0.0005_s-1_400_K__Condition_dessai_3_MH6_trait.txt',
                  '2018.02.20_Mo_QS_C___0.0005_s-1_400_K__Condition_dessai_5_B3_trait.txt',
                  '2018.02.20_Mo_QS_C___0.0005_s-1_400_K__Condition_dessai_5_B4_trait.txt']

filenamesQS_2_293 = ['2018.02.12_Mo_QS_C___0.05_s-1_293_K__Condition_dessai_1_MH1_trait.txt',
             '2018.02.12_Mo_QS_C___0.05_s-1_293_K__Condition_dessai_1_MH2_trait.txt']

filenamesDyn293 =['2018.03.16_Mo_pur_DYN_C___1311_s-1_293_K__708_MH8_trait.txt',
             '2018.03.16_Mo_pur_DYN_C___1313_s-1_293_K__705_B5_trait.txt',
             '2018.03.16_Mo_pur_DYN_C___1314_s-1_293_K__707_MH7_trait.txt',
             '2018.03.16_Mo_pur_DYN_C___1328_s-1_293_K__706_B6_trait.txt']

filenamesDyn80 =['2018.03.19_Mo_pur_DYN_C___1299_s-1_80_K__710_B7_trait.txt',
                 '2018.03.19_Mo_pur_DYN_C___1308_s-1_80_K__712_MH9_trait.txt']

filenamesDyn500 =['2018.03.21_Mo_pur_DYN_C___951_s-1_500_K__714_MH11_trait.txt']

filenamesDyn800 =['2018.03.21_Mo_pur_DYN_C___1062_s-1_800_K__716_MH13_trait.txt']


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
dataQS293 = load_experimental_dataQS(filenamesQS293)
dataQS400 = load_experimental_dataQS(filenamesQS400)
dataQS_2_293 = load_experimental_dataQS(filenamesQS_2_293)
dataDyn293 = load_experimental_dataDyn(filenamesDyn293)
dataDyn80 = load_experimental_dataDyn(filenamesDyn80)
dataDyn500 = load_experimental_dataDyn(filenamesDyn500)
dataDyn800 = load_experimental_dataDyn(filenamesDyn800)


#Allocation and definition
FixedStrain=np.array([0.05,0.1,0.2])
strainRateQS=5.0e-4
refStrainRate = 5.0e-4
strainRateQS_2=5.0e-2
T_ref=293.0
T_melt=2900.0

T_QS=400.0
T_Dyn=np.array([80.0,500.0,800.0])

logTheta_QS=np.log((T_QS-T_ref)/(T_melt-T_ref))
logTheta_80=np.log(np.abs((T_Dyn[0]-T_ref)/(T_melt-T_ref)))
logTheta_500=np.log((T_Dyn[1]-T_ref)/(T_melt-T_ref))
logTheta_800=np.log((T_Dyn[2]-T_ref)/(T_melt-T_ref))

dataDyn=[dataDyn80,dataDyn500,dataDyn800]


def f(x, a):
    return a*x

def computeThermalSofteningSensitivity(FixedStrain):
    sigmaQS_ref = []
    sigmaQS = []
    sigmaDyn_ref = []
    sigmaDyn = []
    strainRate = []
    strainRate_ref = []
    
    #####Quantities at strain rate 5e-4 s^-1
    ##Extract reference data, T=293K
    for i, (eps_exp, sig_exp) in enumerate(dataQS293, start=1):
        index=np.where(np.isclose(eps_exp,FixedStrain,atol=4e-05))[0]
        meanS=np.mean(sig_exp[index])     
        sigmaQS_ref.append(meanS)

    ##Extract tested data
    for i, (eps_exp, sig_exp) in enumerate(dataQS400, start=1):
        index=np.where(np.isclose(eps_exp,FixedStrain,atol=4e-05))[0]
        meanS=np.mean(sig_exp[index])     
        sigmaQS.append(meanS)

    #sigmaQS=np.insert(sigmaQS,0,np.mean(sigmaQS_ref))
    RelVarSigmaQSLog=np.log(-(sigmaQS-np.mean(sigmaQS_ref))/np.mean(sigmaQS_ref))

    #####Quantities at strain rate ~1e3 s^-1

    ##Extract reference data, T=293K
    for i, (eps_exp, sig_exp,strainRate_exp) in enumerate(dataDyn293, start=1):
        index=np.where(np.isclose(eps_exp,FixedStrain,atol=1.0e-3))[0]
        meanS=np.mean(sig_exp[index])     
        sigmaDyn_ref.append(meanS)
        strainRate_ref.append(np.mean(strainRate_exp[index]))

    ##Extract tested data
    for j,dd in enumerate(dataDyn):
        sigmaDyn.append([])
        strainRate.append([])
        for i, (eps_exp, sig_exp,strainRate_exp) in enumerate(dd, start=1):
            index=np.where(np.isclose(eps_exp,FixedStrain,atol=1.0e-3))[0]
            if len(index)==0:
                index=np.where(np.isclose(eps_exp,FixedStrain,atol=4.0e-2))[0]
            meanS=np.mean(sig_exp[index])     
            sigmaDyn[j].append(meanS)
            strainRate[j].append(np.mean(strainRate_exp[index]))

    ##Compute relative variation of stress
    RelVarSigmaDynLog = []
    for j,SDynj in enumerate(sigmaDyn):
        RelSig = np.log(np.abs(-(SDynj-np.mean(sigmaDyn_ref))/np.mean(sigmaDyn_ref)))
        RelVarSigmaDynLog.append(RelSig)
        
    return RelVarSigmaQSLog,RelVarSigmaDynLog,strainRate

logTheta=np.empty(len(FixedStrain),dtype=object)
LogRelVarSigmaQS=np.empty(len(FixedStrain),dtype=object)
LogRelVarSigmaDyn=np.empty(len(FixedStrain),dtype=object)
LogRelVarS=np.empty(len(FixedStrain),dtype=object)
strainRateDyn=np.empty(len(FixedStrain),dtype=object)
popt=np.zeros(len(FixedStrain))

logThetaQSArray=logTheta_QS*np.ones(4)
logTheta80Array=logTheta_80*np.ones(2)
logTheta500Array=logTheta_500*np.ones(1)
logTheta800Array=logTheta_800*np.ones(1)

for idd,strain in enumerate(FixedStrain):
    LogRelVarSigmaQS[idd],LogRelVarSigmaDyn[idd],strainRateDyn[idd]=computeThermalSofteningSensitivity(strain)
    LogRelVarSigD=np.concatenate(LogRelVarSigmaDyn[idd])
    LogRelVarS[idd]=np.concatenate((LogRelVarSigmaQS[idd],LogRelVarSigD))
    logTheta[idd]=np.concatenate([logThetaQSArray,logTheta80Array,
            logTheta500Array,logTheta800Array])
    #Add the point (0,0) associated with the melting point
    LogRelVarS[idd]=np.insert(LogRelVarS[idd],0,0.0)
    logTheta[idd]=np.insert(logTheta[idd],0,0.0)
    #Make a linear fit
    buf, pcov = curve_fit(f, logTheta[idd], LogRelVarS[idd])
    popt[idd]=buf[0]


print("popt",popt)
colorList=['r','b','g','m','c']
colorFit=[mcolors.CSS4_COLORS["orange"],mcolors.CSS4_COLORS["darkcyan"],mcolors.CSS4_COLORS["darkviolet"]]
fig, axes = plt.subplots(1, 1, figsize=(9,9))
#fig.set_dpi(500)
for idd,strain in enumerate(FixedStrain):
    axes.plot(np.array([0.0]),np.array([0.0]),'ks')
    axes.plot(logThetaQSArray,LogRelVarSigmaQS[idd],colorList[idd]+'o',label=r"$\varepsilon= $"+str(strain)+","+r"$ \dot{\varepsilon}= $"+str(refStrainRate)+r"$ s^{-1},$"+"T=400 K")
    #axes.plot(logTheta80Array,LogRelVarSigmaDyn[idd][0],colorList[idd]+'+',label=r"$\varepsilon= $"+str(strain)+","+r" $\dot{\varepsilon}= $"+str(strainRateDyn[idd][0])+r"$ s^{-1},$"+"T=80 K")
    axes.plot(logTheta500Array,LogRelVarSigmaDyn[idd][1],colorList[idd]+'s',label=r"$\varepsilon= $"+str(strain)+","+r" $\dot{\varepsilon}= $"+str(strainRateDyn[idd][1])+r"$ s^{-1},$"+"T=500 K")
    axes.plot(logTheta800Array,LogRelVarSigmaDyn[idd][2],colorList[idd]+'^',label=r"$\varepsilon= $"+str(strain)+","+r" $\dot{\varepsilon}= $"+str(strainRateDyn[idd][2])+r"$ s^{-1},$"+"T=800 K")
    axes.plot(logTheta[idd], f(logTheta[idd],popt[idd]),color=colorFit[idd],linestyle='-',label="fit, "+r"$\varepsilon= $"+str(strain)+", m="+str(np.round(popt[idd],2)))
axes.grid()
axes.set_xlabel(r'$\ln(\theta_*)$')
axes.set_ylabel(r'$\ln \left|\frac{\Delta \sigma}{\sigma}\right|$')
plt.tight_layout()
axes.legend(loc="best")
repo="pictures/"
plt.savefig(repo+'plot.png', dpi=500)

plt.show()

