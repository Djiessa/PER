#!/usr/bin/env python3
"""
Traction 2D Q1 (Total Lagrangien) + HYPLIB (variational constitutive integrator)
"""

import sys
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from copy import deepcopy
import time as moduletime
import re

# HYPLIB path
sys.path.append(os.path.expandvars('$HYPLIB_DEVROOT/pythonSrc'))
from material.hyperelastoplasticity.hyperelastoplasticity import (
    hyperelastoplasticity, isotropicHyperelastoplasticity
)
from material.hyperelastoplasticity.thermohyperelastoplasticity import isotropicThermohyperelastoplasticity
from material.hyperelastoplasticity.variationalConstitutiveIntegrator import (
    LagrangianVariationalConstitutiveIntegrator
)
from utils.exportMaterialPoints import exportMaterialPointsCollection
from utils.export import export

class meshWrapper:
    def __init__(self,coor,connec):
        self.coor=coor
        self.connec=connec

class finiteElementSimulation:

    def __init__(self,data_path,data,Lx,Ly,nx,ny,Ubar_total,n_steps,temperature):
        self.data_path=data_path
        self.data=data
        self.Lx=Lx
        self.Ly=Ly
        self.nx=nx
        self.ny=ny
        self.n_steps = n_steps
        self.Ubar_total = Ubar_total
        self.temperature=temperature
        self.expeTestNumber = 0


        self.coords, self.conn,self.edges = self.getMeshData(Lx, Ly, nx, ny)
        self.elem_data = self.precompute_element_data(self.coords, self.conn)

    def buildVariationalConstitutiveUpdate(self):
        ###Build variational constitutive update
        with open(self.data_path, 'r') as f:
            Energies=isotropicThermohyperelastoplasticity.readThermoElasticMaterialParameters(f)
            plasticCriterion=isotropicThermohyperelastoplasticity.readHardeningMaterialParameters(f)
            PrimalviscoplasticPotential=isotropicThermohyperelastoplasticity.readPlasticPotentialMaterialParameters(f,plasticCriterion)
            thermohyperelastoplasticModel=isotropicThermohyperelastoplasticity(Energies,plasticCriterion,PrimalviscoplasticPotential)
            self.integrator=LagrangianVariationalConstitutiveIntegrator(thermohyperelastoplasticModel)     


    def writeMatFile(self,params):
        dicoReplace = {
           'M':params[0],
           'TREF':params[1]}

        keys=np.array(list(dicoReplace))
        # open the file in lecture mode
        with open(self.data_path, 'r') as f_in:
            lines = f_in.readlines()

        # open the file in writing mode
        with open(self.data_path, 'w') as f_out:
            for ligne in lines:
                mots = np.array(ligne.split())
                presentKeywords=np.intersect1d(keys,mots)
                if (len(presentKeywords)==0) or (len(presentKeywords)==1):
                    f_out.write(ligne)
                #else:
                elif len(presentKeywords)==2:
                    for keyword in presentKeywords:
                        loc=np.where(mots==keyword)[0][0]
                        mots[loc + 1] = str(dicoReplace[keyword])  # Remplacer la valeur après le mot-clé
                    ligne = " ".join(mots) + '\n'
                    f_out.write(ligne)                    

        
    # ----------------------------- utilitaires EF --------------------------------

    def gauss_2x2(self):
        g = 1.0 / np.sqrt(3.0)
        pts = [(-g, -g), ( g, -g), ( g,  g), (-g,  g)]
        wts = [1.0, 1.0, 1.0, 1.0]
        return pts, wts

    def q1_shape_grad_parent(self,xi: float, eta: float) -> np.ndarray:
        dN = np.array([
            [-(1.0 - eta), -(1.0 - xi)],
            [+(1.0 - eta), -(1.0 + xi)],
            [+(1.0 + eta), +(1.0 + xi)],
            [-(1.0 + eta), +(1.0 - xi)],
        ], dtype=float) * 0.25
        return dN

    def q1_shape_parent(self,xi: float, eta: float) -> np.ndarray:
        N = np.array([(1.0 - xi)*(1.0 - eta),(1.0 + xi)*(1.0 - eta),
            (1.0 + xi)*(1.0 + eta),(1.0 - xi)*(1.0 + eta)], dtype=float) * 0.25
        return N

    def F2vec(self,F2x2: np.ndarray) -> np.ndarray:
        # Plane strain strict : F33 = 1.0 (pas d'isochorie forcée !)
        # - HYPLIB attend ici un tenseur F "5-composantes" : [F11, F21, F12, F22, F33].
        F11, F12 = F2x2[0, 0], F2x2[0, 1]
        F21, F22 = F2x2[1, 0], F2x2[1, 1]
        return np.array([F11, F21, F12, F22, 1.0], dtype=float)

    def element_BF(self,dN_dX: np.ndarray) -> np.ndarray:
        B = np.zeros((4, 8))
        for a in range(4):
            dNdx, dNdy = dN_dX[a, 0], dN_dX[a, 1]
            B[0, 2*a    ] = dNdx       # dF11/d(ux_a) et dF12/d(ux_a)
            B[1, 2*a + 1] = dNdx       # dF21/d(uy_a) et dF22/d(uy_a)
            B[2, 2*a    ] = dNdy
            B[3, 2*a + 1] = dNdy
        return B

    def computeDeformationGradient(self,dN_dX: np.ndarray,Ue):
        duxdX = np.dot(dN_dX[:, 0], Ue[0::2])  # d(ux)/dX
        duydX = np.dot(dN_dX[:, 0], Ue[1::2])  # d(uy)/dX
        duxdY = np.dot(dN_dX[:, 1], Ue[0::2])  # d(ux)/dY
        duydY = np.dot(dN_dX[:, 1], Ue[1::2])  # d(uy)/dY    
        F2 = np.array([[1.0 + duxdX, duxdY], [duydX, 1.0 + duydY]], dtype=float)
        return F2

    def build_rect_mesh(self,Lx, Ly, nx, ny):
        xs = np.linspace(0.0, Lx, nx + 1)
        ys = np.linspace(0.0, Ly, ny + 1)
        coords = np.array([[x, y] for j, y in enumerate(ys) for i, x in enumerate(xs)], dtype=float)

        def nid(i, j): return j * (nx + 1) + i

        conn = []
        for j in range(ny):
            for i in range(nx):
                conn.append([nid(i, j), nid(i+1, j), nid(i+1, j+1), nid(i, j+1)])
        conn = np.array(conn, dtype=int)

        edges = {
            'bottom': [nid(i, 0) for i in range(nx + 1)],
            'top':    [nid(i, ny) for i in range(nx + 1)],
            'left':   [nid(0, j) for j in range(ny + 1)],
            'right':  [nid(nx, j) for j in range(ny + 1)],
        }
        return coords, conn, edges

    def precompute_element_data(self,coords: np.ndarray, conn: np.ndarray):
        pts, wts = self.gauss_2x2()
        elem_data = []
        for nodes in conn:
            Xe = coords[nodes, :]
            x0, y0 = Xe[0]; x1, y1 = Xe[1]; x3, y3 = Xe[3]
            hx = x1 - x0; hy = y3 - y0
            J = np.array([[hx / 2.0, 0.0], [0.0, hy / 2.0]])
            detJ = np.linalg.det(J)
            invJ=np.linalg.inv(J)

            dN_dX_gps, B_gps, vol_gps, X_gps = [], [], [] ,[]
            for (xi, eta), w in zip(pts, wts):
                N_xi= self.q1_shape_parent(xi, eta)
                X_gg = np.dot(Xe.T,N_xi)
                dN_dxi = self.q1_shape_grad_parent(xi, eta)     # (4,2)
                dN_dX  =dN_dxi @ invJ                   # (4,2)
                B   = self.element_BF(dN_dX)
                X_gps.append(X_gg)
                dN_dX_gps.append(dN_dX)
                B_gps.append(B)
                vol_gps.append(detJ * w)                   # 4 pts * detJ → aire
            edofs = np.ravel([[2*n, 2*n+1] for n in nodes])
            elem_data.append(dict(nodes=nodes, dN_dX_gps=dN_dX_gps,X_gps=X_gps, B_gps=B_gps, vol_gps=vol_gps, edofs=edofs))
        return elem_data

    # ------------------------------ Assemblage global -----------------------------

    def assemble_system(self,U, state, A_cache,dt):
        """Assemble les forces internes R et la tangente K au chargement courant.
        - Formulation Total Lagrangien : F = I + Grad(U) en configuration de référence.
        - Plane strain : F33=1, J=det(F2).
        - Tangente matérielle
        """

        ndof = U.size
        R = np.zeros(ndof); K = np.zeros((ndof, ndof))
        out_cache = []
         #parametre de convergence 
        #TOL = 1.0e-15
        TOL = 1.0e-3
        MaxIterations = 100

        for e, ed in enumerate(self.elem_data):
            edofs = ed['edofs']
            Ue = U[edofs]
            for gp, (B, vol) in enumerate(zip(ed['B_gps'], ed['vol_gps'])):
                #Extract the gradient of shape functions
                dN_dX = ed['dN_dX_gps'][gp]
                # Compute the deformation gradient
                F2=self.computeDeformationGradient(dN_dX,Ue)
                J2 = np.linalg.det(F2)
                F5 = self.F2vec(F2)
                gp_state = state[e][gp]
               
                   #   nouveau pk1
                if 'PK1_prev' in gp_state:
                    PK1_k = gp_state['PK1_prev'].copy()
                    PK1km1 = gp_state['PK1_prev'].copy()
                else:
                    PK1_k = np.zeros(5)
                    PK1km1 = np.zeros(5)
                   # energie interne 
                if 'intE' in gp_state:
                    internalEnergy_prev = gp_state['intE']
                else:
                    internalEnergy_prev = 0.0
                       # nouveau F
                if 'F_prev' in gp_state:
                        dF = F5 - gp_state['F_prev']
                else:
                        dF = np.zeros(5)   

            

                # Integrate constitutive equations
                 # nouvel appel 
                #dicoInput= {'F': F5, 'FPn': gp_state['FP'], 'Wn': gp_state['W'], 'Pn': gp_state['P']}
                #appel constitutif directe 
                #out = self.integrator.computeForce(dicoInput)
                dicoInput_k = {
                    'F': F5,
                    'FPn': gp_state['FP'],
                    'Wn': gp_state['W'],
                    'Pn': gp_state['P'],   
                    'Tn': gp_state['T'],        # Température
                    'T': gp_state['T'], 
                    'intEn': gp_state.get('intE', 0.0),    # Énergie interne
                    'Entn': gp_state.get('Ent', 0.0)         
                      }
                
                if (np.linalg.norm(PK1_k))> 1e-12:


                    stopResidual = np.linalg.norm(PK1_k - np.zeros(5)) / (np.linalg.norm(PK1_k) )
                else:

                 stopResidual =0.01
                n = 0
                conv = True
                while (stopResidual > TOL):
                      #PK1km1 = PK1_0.copy()
                     PK1_0 = PK1_k.copy()
                      
                   
                     PK1_0Half = 0.5 * (PK1_0 + PK1km1)  #contrainte , puis calcul de l energie interne 
                     internalEnergy = internalEnergy_prev + np.dot(PK1_0Half, dF)
                  
                     dicoInput_k['intE'] = internalEnergy
                      #dicoInput_k = {..., 'intE': internalEnergy}
                     Output_k = self.integrator.computeForce(dicoInput_k)
                     PK1_k = Output_k['PK1']
                     stopResidual = np.linalg.norm(PK1_k - PK1_0) / (np.linalg.norm(PK1_0) )
                   
    
                     if (n >= MaxIterations):
                         conv = False
                         raise ValueError(f"Non convergence de la boucle de point fixe pour l'élément {e}, GP {gp}")
                     
                     n += 1


                      #P5 = out['PK1']; S = out['S']; FPv = out['FP']; W = out['W']; Psc = out['P']
                        #stockage des nouvelles valeurs 
            P5 = PK1_k;   S = Output_k['S'];FPv = Output_k['FP'];W = Output_k['W']; Psc = Output_k['P'];
            dPdt = (Psc - gp_state['P']) / dt; P4 = np.array([P5[0], P5[1], P5[2], P5[3]], dtype=float);    dPdt= (Psc-gp_state['P'])/dt;
            P4 = np.array([P5[0], P5[1], P5[2], P5[3]], dtype=float)
    
            #Compute residual
            R[edofs] += (B.T @ P4) * vol
            # tangente numérique
            A,lamb,ANN = self.integrator.getTangent(1.0,0.0,dicoInput_k)
            # cache
            A_cache[e][gp] = A
            #Compute elemental matrix
            Ke = (B.T @ A @ B) * vol
            #Contribution to the global matrix
            K[np.ix_(edofs, edofs)] += Ke
            #Storage for output
            #nouvelle valeur 
            out_cache.append({'e': e, 'gp': gp, 'P5': P5.copy(), 'S': S.copy(),
             'FP': FPv.copy(), 'W': float(W), 'P': float(Psc),'dPdt': float(dPdt),'F5': F5.copy(),'intE': float(internalEnergy),
            'PK1_prev': P5.copy(), 'Ent': float(Output_k.get('Ent', gp_state.get('Ent', 0.0))),   'T': float(Output_k.get('T', gp_state['T'])), 
            'F_prev': F5.copy()})

        # retour complet
        return dict(R=R, K=K, out_cache=out_cache)


    def getMeshData(self,Lx=1.0, Ly=1.0, nx=2, ny=2):
        coords, conn, edges = self.build_rect_mesh(Lx, Ly, nx, ny)
        return coords,conn,edges


    # ------------------------------- Boucle globale -------------------------------

    def run(self, newton_maxit=100,TOL_CONV=1.0e-2):
        t0 = moduletime.process_time()
        # 1) build variational constititive update: done in buildVariationalConstitutiveUpdate function

        # 2) mesh & pre-computation
        ne = self.conn.shape[0]; ngp = 4
        nnode = self.coords.shape[0]; ndof = 2*nnode
        all_dofs = np.arange(ndof)

        # 3) états internes initiaux+ajout
        state = [[{'FP': np.array([1.,0.,0.,1.,1.]), 'F_prev': np.array([1.,0.,0.,1.,1.]),
                    'intE': 0.0,  'Ent': 0.0,  'PK1_prev': np.zeros(5),
                   
                    'W':0.0, 'P':0.0, 'T':self.temperature} for _ in range(ngp)]
                 for _ in range(ne)
                 
                 ]

        # 4) Initialisation of A_cache 
        A_cache = [[np.zeros((4,4)) for _ in range(ngp)] for _ in range(ne)]  # petite raideur num

        # 5) C.L. (Dirichlet)
        # Physique représentée :
        #   - Bas : uy=0 sur toute la ligne → pas de déplacement vertical.
        #   - Haut : déplacement imposé : uy=Ubar(t), ux libre (contraction latérale autorisée au bord chargé).
        #   - Côté droit: libre
        #   - Côté gauche: ux=0
        fixed_map = {}
        for n in self.edges['bottom']:
            #fixed_map[2*n + 0] = 0.0   # ux = 0
            fixed_map[2*n + 1] = 0.0   # uy = 0

        for n in self.edges['left']:
            fixed_map[2*n + 0] = 0.0   # ux = 0
            #fixed_map[2*n + 1] = 0.0   # uy = 0        

        # Haut : uy sera imposé plus bas via Ubar_trial (ux libre)

        U = np.zeros(ndof)
        step_data = {'per_gp': [], 'U': [], 'strainRate' : [0.0]}

        # 6) Pilotage adaptatif de l’incrément imposé
        #    - base_inc = Ubar_total / n_steps
        base_inc = self.Ubar_total / self.n_steps
        inc = base_inc

        currentTime = 0.0
        s = 0
        Ubar_cum = 0.0
        converged = True
          #boucle sur les increments
        while Ubar_cum < self.Ubar_total - 1e-15:
            s += 1

            if not(converged):
                # inc/=2.0
                inc/=5.0


            ##Define the time step
            Ubar_trial = Ubar_cum + inc
            averageStretchRate,averageStrainRate=self.computeAverageStretchRate(Ubar_cum,Ubar_trial)
            dt=inc/(self.Ly*averageStretchRate)                

            fixed_vals = deepcopy(fixed_map)

            if s>1:
                #The first step is dedicated to compute the dilatation due to the prescribed temperature
                currentTime+=dt 
                Ubar_trial = Ubar_cum + inc
                for n in self.edges['top']:
                    fixed_vals[2*n + 1] = -Ubar_trial    #compression 

                for dof, val in fixed_vals.items():
                    U[dof] = val
            else:
                Ubar_trial = Ubar_cum


            ##Make a prediction on free dofs based on a linear interpolation of the loading
            if Ubar_cum>0.0:
                alpha=inc/Ubar_cum
            else:
                alpha=0.0

                
            fixed_dofs = sorted(fixed_vals.keys())
            free_dofs = np.setdiff1d(all_dofs, fixed_dofs)
            ##Make a prediction on free dofs based on a linear interpolation of the loading
            U[free_dofs]*=(1.0+alpha)

            self.integrator.constitutiveModel.setTimeStep(dt)

            print(f"####Step {s},currentTime={currentTime:.10f}, Ubar={Ubar_cum:.10f}####")
            # Newton
            converged = False
            it=0
            while(True):
                assembled = self.assemble_system(U, state, A_cache,dt)
                R = assembled['R']; K = assembled['K']; out_cache = assembled['out_cache']

                Kff = K[np.ix_(free_dofs, free_dofs)]
                Rf  = R[free_dofs]

                RHS=-Rf
                dUf = np.linalg.solve(Kff,RHS)
                U[free_dofs]+=dUf

                Rnorm = np.linalg.norm(Rf)

                print('k = '+str(it)+' eme iteration, norm(r) = '+str(Rnorm))

                it+=1
                # convergence ?
                if Rnorm<=TOL_CONV:
                    converged = True
                     #internal energie la 
                    #Storage of data
                    # commit états internes (cohérents avec U)
                    for oc in out_cache:
                        e, gp = oc['e'], oc['gp']
                        state[e][gp]['FP'] = oc['FP']
                        state[e][gp]['W']  = oc['W']
                        state[e][gp]['P']  = oc['P']
                        state[e][gp]['S']  = oc['S']  
                         # ajout de sauvegarde 
                        state[e][gp]['Ent'] = oc['Ent']    
                        state[e][gp]['intE'] = oc['intE']  
                        state[e][gp]['PK1_prev'] = oc['PK1_prev']  
                        state[e][gp]['T'] = oc['T'] 
                        state[e][gp]['F_prev'] = oc['F_prev']
                     
                       

                    step_data['per_gp'].append(out_cache)
                    step_data['U'].append(U.copy())
                    step_data['strainRate'].append(averageStrainRate)
                    if s==1:
                        Ubar_cum = U[2*self.edges['top'][0]+1]
                    else:
                        Ubar_cum = Ubar_trial
                    print(f"Pas {s} accepté en {it+1} itérations, Ubar={Ubar_cum:.10f}, inc={inc:.10f},time step={dt:.10f}")    
                    break

                if it>newton_maxit:
                    converged = False
                    print(f"non convergence detected")
                    print(f"reduce load increment")
                    ##restore U at previous converged load increment
                    if s>1:
                        U=step_data['U'][s-2]
                    else:
                        U = np.zeros(ndof)
                    s-=1
                    currentTime-=dt
                    break

        print("CPU time: ",moduletime.process_time()-t0," seconds")        
        return step_data

    # ------------------------------ Post-traitement -------------------------------

    def computeAverageStretchRate(self,Ubar_cum,Ubar_trial):
        #Compute deformation gradient
        Fn=1.0+(Ubar_trial/self.Ly);Fprev=1.0+(Ubar_cum/self.Ly)
        #Compute logarithmic strains
        Epsn=self.computeLogarithmicStrain(Fn);Epsprev=self.computeLogarithmicStrain(Fprev);DeltaEps=Epsn-Epsprev
        #Extract the strain interval from experimental data
        indices=np.where(np.logical_and(self.data[self.expeTestNumber][0]>Epsprev,self.data[self.expeTestNumber][0]<Epsn))[0]
        EpsExpeInterval=self.data[self.expeTestNumber][0][indices]
        EpsExpeInterval=np.insert(EpsExpeInterval,0,Epsprev);EpsExpeInterval=np.insert(EpsExpeInterval,len(EpsExpeInterval),Epsn)
        #Do the same with strain rate
        dEpsExpeInterval=self.data[self.expeTestNumber][2][indices]
        dEpsInterp=np.interp(np.array([Epsprev,Epsn]),self.data[self.expeTestNumber][0],self.data[self.expeTestNumber][2])
        dEpsExpeInterval=np.insert(dEpsExpeInterval,0,dEpsInterp[0]);dEpsExpeInterval=np.insert(dEpsExpeInterval,len(dEpsExpeInterval),dEpsInterp[1])
        #Integrate the strain rate w.r.t. the strain path
        int_dEpsExpeInterval=np.trapz(dEpsExpeInterval,x=EpsExpeInterval)
        #Compute the strain rate average along the strain path
        dEpsExpeAve=int_dEpsExpeInterval/DeltaEps
        #Compute the stretch rate or average rate of deformation gradient
        dFExpeAve=dEpsExpeAve*Fn        
        return dFExpeAve,dEpsExpeAve
    
    def computeLogarithmicStrain(self,F):
        #input data: deformation gradient component in longitudinal direction
        eps=np.log(F)
        return eps
    
    def extractNormalComponents(self,step_data):

        ne = self.conn.shape[0]; ngp = 4; nsteps = len(step_data['per_gp'])
        S22 = np.zeros((nsteps, ne, ngp))
        F22 = np.zeros((nsteps, ne, ngp))

        for s in range(nsteps):
            for oc in step_data['per_gp'][s]:
                e = oc['e']; gp = oc['gp']
                S = oc['S'];F5 = oc['F5']
                S22[s,e,gp]=S[1]
                F22[s,e,gp]=F5[3]

        S22_avg = S22.mean(axis=(1,2))#;S22_avg=np.insert(S22_avg,0,0.0)
        F22_avg = F22.mean(axis=(1,2))#;F22_avg=np.insert(F22_avg,0,1.0)
        DeltaF22ThermalExpansion=F22_avg[0]-1.0
        F22_avg-=DeltaF22ThermalExpansion
        return S22_avg,F22_avg

    def extractStrainRate(self,step_data):
        strainRate = np.array(step_data['strainRate'])
        return strainRate
    
    
    def save(self,step_data):
        """
        Sauvegarde un .npz avec U par pas + champs moyens par GP/élément.
        """
        ne = self.conn.shape[0]; ngp = 4; nsteps = len(step_data['per_gp'])

        P11 = np.zeros((nsteps, ne, ngp)); P21 = np.zeros_like(P11)
        P12 = np.zeros_like(P11);          P22 = np.zeros_like(P11); P33 = np.zeros_like(P11)
        S11 = np.zeros_like(P11); S22 = np.zeros_like(P11); S33 = np.zeros_like(P11); S12 = np.zeros_like(P11)
        FP  = np.zeros((nsteps, ne, ngp, 5))
        Wfree = np.zeros((nsteps, ne, ngp)); Pscal = np.zeros((nsteps, ne, ngp));Entropy = np.zeros((nsteps, ne, ngp))
        TQCoef = np.zeros((nsteps, ne, ngp));dPdt = np.zeros((nsteps, ne, ngp))
        F11 = np.zeros_like(P11); F21 = np.zeros_like(P11); F12 = np.zeros_like(P11); F22 = np.zeros_like(P11)

        for s in range(nsteps):
            for oc in step_data['per_gp'][s]:
                e = oc['e']; gp = oc['gp']
                P5 = oc['P5']; S = oc['S']; F5 = oc['F5']
                P11[s,e,gp], P21[s,e,gp], P12[s,e,gp], P22[s,e,gp], P33[s,e,gp] = P5
                S11[s,e,gp], S22[s,e,gp], S33[s,e,gp], S12[s,e,gp] = S[0], S[1], S[2], S[3]
                FP[s,e,gp,:] = oc['FP']; Wfree[s,e,gp] = oc['W']; Pscal[s,e,gp] = oc['P']
                Entropy[s,e,gp] = oc['Ent'];TQCoef[s,e,gp] = oc['TQCoef'];dPdt[s,e,gp] = oc['dPdt']
                F11[s,e,gp], F21[s,e,gp], F12[s,e,gp], F22[s,e,gp] = F5[0], F5[1], F5[2], F5[3]

        np.savez('fem_variational_traction_results.npz',
                 coords=self.coords, conn=self.conn, U_per_step=step_data['U'],
                 P11=P11, P21=P21, P12=P12, P22=P22, P33=P33,
                 S11=S11, S12=S12, S22=S22, S33=S33,
                 FP=FP, Wfree=Wfree, P=Pscal,Ent=Entropy,TQCoef=TQCoef,dPdt=dPdt,
                 F11=F11, F21=F21, F12=F12, F22=F22,strainRate=np.array(step_data['strainRate']))
        print('Données sauvegardées : fem_variational_traction_results.npz')


    def post_process_ToParaview(self):
        outfile="fem_variational_traction_results.npz"
        npzfile = np.load(outfile)
        ne = conn.shape[0]; nsteps = npzfile['U_per_step'].shape[0]

        ######Extract quantities at nodes to Paraview ############    
        U=npzfile['U_per_step']
        U1nodal=U[:,0::2].T
        U2nodal=U[:,1::2].T


        nameFile='U';extension='.vtu'
        repo='vtkFiles/'
        myMesh=meshWrapper(self.coords,self.conn)
        exportedDataU=export(nameFile,extension,repo,myMesh,U1nodal=U1nodal,U2nodal=U2nodal)

        for k in range(nsteps):
            exportedDataU.exportParaview(k)

        ######Extract quantities at integration points to Paraview############
        X_gps=np.empty(ne,dtype=object)

        for e in range(ne):
            X_gps[e]=np.ravel(self.elem_data[e]['X_gps']).reshape(4,2)

        X_gps=np.vstack((X_gps))
        X_gps=np.asfortranarray(X_gps)

        NumberMatPoints=X_gps.shape[0]

        #Initialization of arrays
        P11=np.zeros((nsteps,NumberMatPoints))
        P21=np.zeros((nsteps,NumberMatPoints))
        P12=np.zeros((nsteps,NumberMatPoints))
        P22=np.zeros((nsteps,NumberMatPoints))   
        P33=np.zeros((nsteps,NumberMatPoints)) 

        F11=np.zeros((nsteps,NumberMatPoints))
        F21=np.zeros((nsteps,NumberMatPoints))
        F12=np.zeros((nsteps,NumberMatPoints))
        F22=np.zeros((nsteps,NumberMatPoints)) 

        S11=np.zeros((nsteps,NumberMatPoints))
        S12=np.zeros((nsteps,NumberMatPoints))
        S22=np.zeros((nsteps,NumberMatPoints))   
        S33=np.zeros((nsteps,NumberMatPoints))     

        Wfree=np.zeros((nsteps,NumberMatPoints))   
        P=np.zeros((nsteps,NumberMatPoints))
        dPdt=np.zeros((nsteps,NumberMatPoints))
        Entropy=np.zeros((nsteps,NumberMatPoints))
        TQCoef=np.zeros((nsteps,NumberMatPoints))        

        FP11=np.zeros((nsteps,NumberMatPoints))
        FP21=np.zeros((nsteps,NumberMatPoints))
        FP12=np.zeros((nsteps,NumberMatPoints))
        FP22=np.zeros((nsteps,NumberMatPoints))   
        FP33=np.zeros((nsteps,NumberMatPoints)) 

        ##Filling arrays
        for k in range(nsteps):
            P11[k,:]=npzfile['P11'][k].flatten()
            P21[k,:]=npzfile['P21'][k].flatten()        
            P12[k,:]=npzfile['P12'][k].flatten()        
            P22[k,:]=npzfile['P22'][k].flatten()        
            P33[k,:]=npzfile['P33'][k].flatten()        
            F11[k,:]=npzfile['F11'][k].flatten()        
            F21[k,:]=npzfile['F21'][k].flatten()        
            F12[k,:]=npzfile['F12'][k].flatten()        
            F22[k,:]=npzfile['F22'][k].flatten()        
            S11[k,:]=npzfile['S11'][k].flatten()
            S12[k,:]=npzfile['S12'][k].flatten()        
            S22[k,:]=npzfile['S22'][k].flatten() 
            S33[k,:]=npzfile['S33'][k].flatten()         
            Wfree[k,:]=npzfile['Wfree'][k].flatten()         
            P[k,:]=npzfile['P'][k].flatten()
            dPdt[k,:]=npzfile['dPdt'][k].flatten()
            Entropy[k,:]=npzfile['Ent'][k].flatten()
            TQCoef[k,:]=npzfile['TQCoef'][k].flatten()            
            FP=npzfile['FP'][k].flatten()   
            FP11[k,:]=FP[0::5]    
            FP21[k,:]=FP[1::5]   
            FP12[k,:]=FP[2::5]    
            FP22[k,:]=FP[3::5]    
            FP33[k,:]=FP[4::5]    

        nameFile='GP'
        matpointsData={'P11':P11.T,'P21':P21.T, \
                       'P12':P12.T,'P22':P22.T,'P33':P33.T , \
                       'S11':S11.T,'S22':S22.T,'S12':S12.T,'S33':S33.T, \
                       'F11':F11.T,'F21':F21.T,'F12':F12.T,'F22':F22.T, \
                       'Wfree':Wfree.T,'P':P.T,'FP11':FP11.T,'FP21':FP21.T,'FP12':FP12.T, \
                       'FP22':FP22.T,'FP33':FP33.T,'Ent':Entropy.T,'TQCoef':TQCoef.T,'dPdt':dPdt.T}

        exportedDataGP=exportMaterialPointsCollection(nameFile,repo,X_gps,{'pointdata':matpointsData})

        for k in range(nsteps):
            exportedDataGP.exportParaview(k)

