import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
def writeToexcel(filePath, ID,shifts,couplings=None): 
    """ we expect ID to be a list of idents (Str) and rest to be tensors of size params by [MOL/FILE ID, Hydrogen(s), network preds(optional), network mean]"""
    shiftHead = ['Mol/File','Atom'] +  ['Net %d'%i  for i in range(shifts.shape[1]-1-2) ] + ['Ensemble']  
    shiftData = [ [  ID[i.long().item()] if idx==0 else i.long().item() if idx==1 else   i.item()        for idx,i in enumerate(j)       ]   for j in shifts]
    if couplings!=None:  
        coupHead = ['Mol/File','Atom1','Atom2'] +  ['Net%d'%i  for i in range(couplings.shape[1]-1-3) ] + ['Ensemble'] 
        couplingData =  [ [  ID[i.long().item()]  if idx==0 else i.long().item() if idx in [ 1,2] else   i.item()        for idx,i in enumerate(j)       ]   for j in couplings]
    with pd.ExcelWriter(filePath, engine="openpyxl", mode="w") as writer:
        pd.DataFrame(shiftData, columns=shiftHead).to_excel(writer, sheet_name="Shifts", index=False)
        if couplings!=None:
            pd.DataFrame(couplingData, columns=coupHead).to_excel(writer, sheet_name="Couplings", index=False) 
    print( "Successfully saved results to %s"%str(filePath)) 






def plotHist( errors,  pth,xlabel='' ,title=None):
    counts,edges    = np. histogram(errors.numpy(), bins='fd')#50)
    centers=( edges[:-1]+ edges[1:] )/2
    res = [ centers,counts,edges        ]
    _=plt.stairs(res[1], res[2], fill=True,  edgecolor='black',alpha=0.5)
    _=plt.ylabel('Count')
    _=plt.grid()
    _=plt.title( title) if not title==None else None
    _=plt.tight_layout()
    _=plt.savefig(pth, bbox_inches='tight' )
    _=plt.close()
    


