


def double(atm):
    ngh=atm.GetNeighbors()[0]#carbon father
    if not ngh.GetAtomicNum()==6:return False
    bds=ngh.GetBonds()
    if sum([ bd.GetBondType()==2 and bd.GetOtherAtom(ngh).GetAtomicNum()!=8 for bd in bds])==1: return True
    return False

def ar(atm):
    ngh=atm.GetNeighbors()[0]# 
    return ngh.GetIsAromatic()


def ald(atm):
    ngh=atm.GetNeighbors()[0]#carbon father
    if not ngh.GetAtomicNum()==6:return False
    bds=ngh.GetBonds()
    if sum([ bd.GetBondType()==2 and bd.GetOtherAtom(ngh).GetAtomicNum()==8 for bd in bds])==1 and sum([ bd.GetBondType()==1 and bd.GetOtherAtom(ngh).GetAtomicNum() in [1,6] for bd in bds])==2: return True
    return False

def EN(atm):
    ngh=atm.GetNeighbors()[0]# father
    if not ngh.GetAtomicNum()==6:return False
    bds=ngh.GetBonds()
    if sum([ bd.GetBondType()==1 and not bd.GetOtherAtom(ngh).GetAtomicNum() in [1,6] for bd in bds])>0: return True
    return False

def NOS(atm):
    ngh=atm.GetNeighbors()[0]# parent
    return ngh.GetAtomicNum() in [7,8,16]


def CH(atm):
    ngh=atm.GetNeighbors()[0]# 
    if not ngh.GetAtomicNum()==6:return False
    bds=ngh.GetBonds()
    if sum([  not bd.GetOtherAtom(ngh).GetAtomicNum() in [1,6] for bd in bds])>0: return False
    return True


def getHTypes(mols):
    atoms=[   i.GetAtoms()  for i in mols ]  
    typ=([ 5 if NOS(j) else 3 if ar(j) else 4 if ald(j) else 2 if double(j) else 1 if EN(j) else 0 if CH(j) else 6     for i in atoms for j in i if j.GetAtomicNum()==1])
    return typ


hTypNames = [  'H-CH','H-CX','H-C=C','H-Aro','H-C=O','H-N_O','Other'                   ]
