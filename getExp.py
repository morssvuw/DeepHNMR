import argparse
import os
import sys
import rdkit.Chem as chem
import pandas as pd
import torch
import matplotlib.pyplot as plt

from ExpNetwork import Ensemb
from DFTPreprocess import encodeMol,getCM,getGroundTruth,toTensor,extractMol
from DFTPost import writeToexcel, plotHist
from Htypes import getHTypes,hTypNames

currentDir=  os.path.dirname(os.path.abspath(__file__))  #this is getting current dir to add files so we could import them

sys.path.insert(0,currentDir) #here we insert path  

#now get args

parser= argparse.ArgumentParser( description="This runs the ensemble of experimental shifts models on a given set of files"  )
parser.add_argument( '-i', '--inputf', type=str, default="Exp_test_mols" ,help='Name of folder containing sdfs for mols to test' )
parser.add_argument( '-o', '--outputf', type=str, default="Exp_test_results" ,help='Name of folder where results are save' )
parser.add_argument( '-w', '--weights', type=str, default="Exp_ensemble" ,help="Name of model's file" )
parser.add_argument( '-n', '--numnets', type=int, default=4 ,help='Number of networks to use 1-4' )
parser.add_argument( '-d', '--device', type=str, default="cpu" ,help='Device to use e.g. gpu, or cpu  if no gpu found uses cpu' )
parser.add_argument( '-p', '--prediction', type=str, default="all" ,help='whether to output predictions from all nets (all) or just the ensemble average (mean)' )
parser.add_argument( '-c', '--channel', type=str, default="EXP" ,help='whether to output DFT averaged shifts (DFT) or empirical shifts, (EXP) default is EXP' )


args= parser.parse_args()   #this gets args
foldToRead= os.path.join(currentDir,args.inputf)
foldToSave= os.path.join(currentDir,args.outputf)
foldToWeights= os.path.join(currentDir,'Models')
excelToSave = os.path.join(foldToSave,'ensemb_results.xlsx')#excel file name 
 
if  not args.device in ['cpu','gpu']:  raise ValueError('Got an unknown device %s, expected cpu or gpu'%args.device) #just to catch unexpected stuff
if  not args.channel in ['EXP','DFT']:  raise ValueError('Got an unknown channel %s, expected DFT or EXP'%args.channel) #just to catch unexpected stuff
if  not args.prediction in ['all','mean']:  raise ValueError('Got an unknown output type %s  expected all or mean'%args.prediction)  
if  not os.path.exists(foldToRead):  raise ValueError('The folder %s  does not exist to read mols'%foldToRead)  
if  not os.path.exists(foldToSave):  raise ValueError('The folder %s  does not exist to save results'%foldToSave)  
if  not os.path.exists(foldToWeights):  raise ValueError('The file %s  does not exist to load models'%foldToWeights)  


foldToWeights= os.path.join(foldToWeights,args.weights)

device= args.device
if device == 'gpu':
     if torch.cuda.is_available() :
         for i in range(  torch.cuda.device_count()  ):#test all available cudas
             try:
                 torch.rand(1,   device = 'cuda:%d'%i)
                 device = 'cuda:%d'%i
                 break
             except:
                 print(  'cuda:%d'%i ,'not usable') 
     else:
         print('No cuda device found')
     if device=='gpu':
         device = 'cpu'
         print(' Failed to use cuda, using cpu')


numnets= args.numnets

if not numnets in list(range(1,5)): print('Wrong number  %d supplied for nets to evaluate, defaulting to 4'%numnets);numnets=4





print('\n Building model\n'  ) 
model=Ensemb( dim=64,num=4,bands=10,lyrs=2,maxpos=100).to(device) 
model.load_state_dict( torch.load(foldToWeights,weights_only=True, map_location=device) )
for i in model.parameters(): i.requires_grad=False

print('\n Finished building model\n'  )



mols,truths =  extractMol(foldToRead,device, shiftsTag='>  <Corrected Empirical Shifts (ppm)>' if args.channel=='EXP' else '>  <DFT networks Conf Averaged Shifts (ppm)>',couplingTag = '>  <DFT networks Conf Averaged Couplings (Hz)>')
htyps =torch.tensor( getHTypes(mols) )
total = len(mols)
allShifts = torch.tensor([])
allJs = torch.tensor([])
allJsTyp = torch.tensor([])
trueShifts = torch.tensor([])
trueCoups = torch.tensor([])
for IDX, mol,truth in zip(range(total), mols,truths):
    #extract tuff
    molT = toTensor(mol,device=device)
    CM = getCM(mol,device=device)
    JMO=CM.add(CM.eq(0)*6)#we dont have >5 bond couplings we make 'self coups' =6 bond to be ignored 
    hyds=molT[:,3].eq(1) 
    JM= JMO.le(5).mul( hyds.view(-1,1)).mul( hyds.view(1,-1))
    hydsI=torch.arange(hyds.shape[0],device=hyds.device)[hyds]
    AtomicNums=molT[...,3:4].unsqueeze(0).repeat(hydsI.shape[0],1,1)
    hidx1=hydsI.view(-1,1,1).repeat(1,molT.shape[0],1)
    hidx2=torch.arange(molT.shape[0],device=molT.device).view(1,-1,1).repeat(hydsI.shape[0],1,1)
    shiftMask =AtomicNums.mul(0).bool() #where shifts for all hydrogens will be
    shiftMask[torch.arange(hydsI.shape[0],device=hyds.device),hydsI]=True
    coupMask = AtomicNums.eq(1).mul(JM[hydsI].le(5).unsqueeze(-1)).bool()
    #now encode
    encodedMol = encodeMol(molT,CM )
    predDFT,predExp= model(encodedMol,range(numnets))##nets by hyds by atoms by 2
    coupMat = torch.eye(molT.shape[0],device=molT.device).mul(0).unsqueeze(0).repeat(predDFT.shape[0],1,1) 
    pred1 = predExp  if args.channel=='EXP' else predDFT
    pred2 = predDFT
    predShifts = pred1[...,:1][:,shiftMask]      
    predCoups = pred2[...,1:][:,coupMask]
    coupMat[:,hidx1[coupMask],hidx2[coupMask]] = predCoups
    coupMat = coupMat.add(  coupMat.permute(0,2,1) ).div(2) 
    predCoups = coupMat[:,torch.tril(JM)]
    predCoupsTyps = JMO[  torch.tril(JM)  ]
    #final result
    trueShifts =torch.cat([ trueShifts  ,  truth[0][:,-1].view(-1,1).cpu()  if not truth[0]==None else  predShifts.T.mean(-1,keepdim=True) .cpu().view(-1,1)*0-50 ])
    trueCoups = torch.cat([ trueCoups,     truth[1][:,-1].view(-1,1).cpu().abs() if not truth[1]==None else  predCoups.T.mean(-1,keepdim=True).cpu().view(-1,1)*0-50         ])
    
    if args.prediction=='all':
        indexShifts = torch.cat([    hydsI.view(-1,1), predShifts.T,  predShifts.T.mean(-1,keepdim=True)   ],dim=-1)
        indexCoups = torch.cat([      torch.tril(JM).nonzero().sort(dim=1).values, predCoups.T, predCoups.T.mean(-1,keepdim=True)  ],dim=-1)
    if args.prediction=='mean': 
        indexShifts = torch.cat([    hydsI.view(-1,1), predShifts.T.mean(-1,keepdim=True) ],dim=-1)
        indexCoups = torch.cat([      torch.tril(JM).nonzero().sort(dim=1).values,   predCoups.T.mean(-1,keepdim=True) ],dim=-1)
    #for some reason couplings are not sorted 
    sortingMask = (indexCoups[:,None, :2] ==truth[1][None, :,:2]).all(dim=-1).long().argmax(dim=0)
    indexCoups = indexCoups[sortingMask]
    allJsTyp = torch.cat([ allJsTyp,     predCoupsTyps[sortingMask].cpu().view(-1,1)       ])
    if not  truth[1]==None: 
        assert torch.allclose( indexCoups[:,:2] ,truth[1][:,:2] )
    indexShifts = torch.cat([  indexShifts[:,:1]*0+IDX,  indexShifts],dim=-1)
    indexCoups = torch.cat([  indexCoups[:,:1]*0+IDX,   indexCoups ],dim=-1)
    allShifts = torch.cat([ allShifts, indexShifts.cpu() ])
    allJs = torch.cat([ allJs, indexCoups.cpu() ])
    print('Finished mol %d out of %d     '%(IDX+1,total), end='\r') 


print(15*'#'+'RESULTS'+15*'#'+'\n')
print('Using %d network ensemble, the average obtained shift error is %.3f (ppm),\n and the couplings error for molecules with ground truth couplings is %.3f (Hz)' %( numnets, allShifts[:,-1:].sub(trueShifts).abs()[trueShifts.view(-1)>0].mean(),   allJs[:,-1:].sub(trueCoups)[trueCoups.view(-1)>-30].abs().mean()  ))
print(15*'#'+'SHIFTS RESULTS PER GROUP'+15*'#'+'\n')

print('Group Name','\tMean Abs Error')
for i in htyps.unique():
    errors = allShifts[:,-1:].sub(trueShifts)[ (htyps==i).mul(trueShifts.view(-1)>0) ]
    print( hTypNames[i.item()] ,'\t',  '%.3f (ppm)'%(errors.abs().mean()) )
    plotHist(   errors,     os.path.join(  foldToSave,'Shifts_for_%s.pdf'%hTypNames[i.item()]  )  , xlabel= 'Error (ppm)', title =hTypNames[i.item()]+'(%.3f ppm)'%errors.abs().mean().item() )
print(15*'#'+'COUPLINGS RESULTS'+15*'#'+'\n')
print('Bonds Away','\tMean Abs Error')
for i in allJsTyp.unique():
    errors = allJs[:,-1:].sub(trueCoups)[ (allJsTyp==i).mul(trueCoups.gt(-30))[:,0] ]
    print( '%dJ'%i.long().item() ,'\t',  '%.3f (Hz)'%(errors.abs().mean()) )
    plotHist(   errors,     os.path.join(  foldToSave,'%d_bond_couplings.pdf'%i.long().item()  )  , xlabel= 'Error (Hz)', title =str( i.long().item())+'J (%.3f Hz)'%errors.abs().mean().item())




print('\n Saving to file')
writeToexcel(excelToSave,   [i for i in os.listdir(foldToRead)  ]  ,allShifts,couplings=allJs)






