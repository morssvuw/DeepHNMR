
import os
import rdkit.Chem as chem
import torch
def extractMol( foldToRead,device, shiftsTag='>  <Hydrogen Shifts (ppm)>',couplingTag = '>  <Hydrogen Couplings (Hz)>'):#puts all in memroy we dont ahve many mols but might need sth different for larger mols
    sdfs = [os.path.join(foldToRead,i) for i in os.listdir(foldToRead)  ] #path to sdfs
    mols =[ chem.MolFromMolFile( i,removeHs=False)  for i in sdfs ]#mol objs from sdfs
    truth = [  getGroundTruth(i,device, shiftsTag=shiftsTag, couplingTag=couplingTag)  for i in sdfs ]  #true shifts and couplings read from sdf file if found else none 
    return mols,truth


def toTensor(mol,device='cpu'):
    conf = mol.GetConformer()
    pos= [conf.GetAtomPosition(i) for i in range(mol.GetNumAtoms()) ]
    atms = [i.GetAtomicNum() for i in mol.GetAtoms() ]
    return torch.tensor( [  [i.x,i.y,i.z,j] for i,j in zip(pos,atms) ] ).to(device)
    

def getGroundTruth(sdf,device, shiftsTag='>  <Hydrogen Shifts (ppm)>',couplingTag = '>  <Hydrogen Couplings (Hz)>'):
    with open(sdf, "r", encoding="utf-8") as f:
        lines = ''.join( f.readlines())
        whereShifts = lines.find(shiftsTag)
        shiftsA =None
        coupsA =None
        if whereShifts!=-1:
            shifts= lines[ whereShifts:].split('\n\n')[0].split('\n')
            shiftsA = torch.tensor( [  [float(j) for j in  i.split() ] for i in shifts[1:]  ] ).to( device)
        whereCoups = lines.find(couplingTag)
        if whereCoups!=-1:
            coups= lines[ whereCoups:].split('\n\n')[0].split('\n')
            coupsA = torch.tensor( [  [float(j) for j in  i.split() ] for i in coups[1:]  ] ).to( device)
    return shiftsA,coupsA


def getCM(mol,upto=5,device='cpu'):
    """ given rdkit mol and upto bonds returns distance matrix/topology upto upto bonds away inclusive  """
    mtrx=chem.GetDistanceMatrix(mol)
    lim=mtrx<=upto
    mtrx=mtrx*lim
    return torch.tensor(mtrx).float().to(device)


def encodeMol(molT,CM,hyds=None):
    assert molT.device==CM.device
    hyds=molT[:,3].eq(1) if hyds==None else hyds#this is done for experimental data, cause we dont have shifts for hydrogens connected to N,O
    D_pairWise = molT[:,:3].view(-1,1,3).sub(molT[:,:3].view(1,-1,3)).square().sum(-1).sqrt() #very inefficient but later could improve
    D_Target= molT[...,:3][hyds].reshape(-1,1,3).sub(molT[...,:3].view(1,-1,3)).square().sum(-1).sqrt()#dist of all atoms to target hyd
    atoms = []
    CMBinary=CM.add(torch.eye(CM.shape[0],device=CM.device)).eq(1)#bonded neighbours
    for atmIdx in range(molT.shape[0]):#for all atoms in mol 
        #Note for hydrogen and single valence atom this creates 'a bug' where atom1=atom2 duplicate since we use summation
        #it does not change direction only doubles vector magnitude, it is not a problem, network learns nevertheless, this was 
        # a little bit easier for me than dealing with edge cases or coming with something better plz feel free to do this a whole lot better
        neighMask =  CMBinary[atmIdx] #row in binary matrix where it connects one bond away
        N = neighMask.sum().long()
        N2 = N.square().long()
        squareMatrix = torch.arange(N2,device=CM.device) #cluster index
        uniqPairs = torch.tril(squareMatrix.view(N,N),diagonal=-1).view(-1).gt(0) if N>1 else torch.tensor(True).to(molT.device).view(1)
        idxUniqPairs = squareMatrix[ uniqPairs ]
        Cmy = idxUniqPairs//N#row number (y) for cluster member (Cm)
        Cmx = idxUniqPairs-Cmy*N#col num (x)
        clustDWise = D_pairWise[neighMask][:,neighMask].reshape(-1)[  idxUniqPairs  ]#cluster pairwisedistance 
        clustA1 = molT[:,3][neighMask][Cmy] #first atom
        clustA2 = molT[:,3][neighMask][Cmx] #second atom
        clustA1ToTar = D_Target[:,neighMask][:,Cmy]#cluster atom1 dist to target
        clustA2ToTar = D_Target[:,neighMask][:,Cmx]#cluster atom2 to target
        atoms.append(  [ clustA1,clustA2, clustA1ToTar,clustA2ToTar, clustDWise ]   ) 
    return atoms 




