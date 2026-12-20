
import torch
Module=torch.nn.Module#less typing define stuff
Param=torch.nn.Parameter
tensor=torch.tensor
L=torch.nn.Linear
LN=torch.nn.LayerNorm
SP=torch.nn.Softplus
A=torch.nn.LeakyReLU
R=torch.nn.ReLU
S=torch.nn.Sequential 
D=torch.nn.Dropout
import matplotlib.pyplot as plt 


class Stage(Module):
    """
    proposed summation layer
    """
    def __init__(self,dim=100):
        super(Stage, self).__init__() 
        self.dim=dim
        self.g=S(LN(dim),L(dim,dim*2),A())
        self.a=S(LN(dim),L(dim,dim*2),A())
        self.c=S(LN(dim*2),L(dim*2,dim),A(),L(dim,dim))  
    def forward(self,x):
        shp=x.shape#b by n by d 
        dim=self.dim 
        up=self.c(self.g(x).sum(1,keepdim=True)+self.a(x ))
        return (up+x)




class Member(Module):
    """ 
    ensemble DFT member
    """
    def __init__(self,dim=50, lyrs=2,maxpos=100,bands=10,meanH=4.5, stdH=2.45,meanJ=-0.36538201570510864,stdJ=6.672985553741455):
        super(Member, self).__init__()#MDLTYP='SUMM'##SUMM  or TRANS
        self.layers=S(*[Stage(dim) for i in range(lyrs)]) 
        self.layersE=S(*[Stage(dim) for i in range(lyrs)]) 
        self.atomEnc=torch.nn.Embedding(256,dim )#encodes atoms  
        self.distNet=S(*[S(L(bands*2,dim))  ])    
        self.atomNet=S(L(dim,dim*2),A(),L(dim*2,dim)) 
        self.dim=dim 
        self.lyrs=lyrs
        self.maxpos=maxpos
        self.bands=bands
        self.read=S(*[S(L(dim,dim//2),A(),L(dim//2,2))   ]) 
        self.readE=S(*[S(L(dim,dim//2),A(),L(dim//2,2))   ]) 
        self.currentInp=0 
        self.currentOut=0 
        self.distNet3=S(*[S(L(bands*2,dim))  ]) ###for neibouhts  
        self.nslvl=0  #DURING TESTING WE DONT USE NOISE,SET ACCORDINGLY IN TRAINING
        self.meanH=meanH
        self.stdH=stdH
        self.meanJ=meanJ
        self.stdJ=stdJ 
    def noisex(self,x): return x+torch.randn(x.shape,device=x.device)* self.nslvl
    def sine(self,x,mx):#x is b seq 1
        """Sin embedding mx is expected max range"""
        freqs=self.noisex(x).div(mx).sub(.5).mul(2**torch.arange(self.bands,device=x.device).view(1,1,-1))
        return torch.cat([freqs.sin(),freqs.cos()],dim=-1)  
    def encodeDist(self,dist): 
        return self.distNet[self.currentInp](self.sine(dist,self.maxpos))   
    def encodeDistPair(self,dist): 
        return self.distNet3[self.currentInp](self.sine(dist,5))    
    def processMol(self,D  ):
        """process atoms in mol   using own subnetworks"""   
        A1 =  [  self.atomEnc(i[0].long().view(-1)).view(1,-1,self.dim) + self.encodeDist(i[2].view(i[2].shape[0],-1,1))    for i in D]  #atom1 embed + atom1ToTargetH
        A2 =  [  self.atomEnc(i[1].long().view(-1)).view(1,-1,self.dim) + self.encodeDist(i[3].view(i[3].shape[0],-1,1))    for i in D]  #atom2 embed + atom2ToTargetH
        pd =  [  self.encodeDistPair( i[4].view(1,-1,1) )      for i in D] #pair wise
        AE = [ self.atomNet(A1[i]+A2[i]+pd[i]).sum(1,keepdim=True) for i in range(len(pd))]  #encode each atom
        AE = torch.cat( AE,dim=1) 
        return AE
    def forward(self, D ):  
        rep=self.processMol(D) 
        lastact=self.layers(  rep ) #batch by atoms by 2 
        dft=self.read[self.currentOut]( lastact) 
        delta_emps=self.readE[self.currentOut](self.layersE(rep)) 
        pred= torch.cat([  dft[...,:1].mul(self.stdH).add(self.meanH), (  delta_emps[...,:1]+dft[...,:1].detach().mul(self.stdH).add(self.meanH)  ) ,
                           dft[...,1:2].mul(self.stdJ).add(self.meanJ), ( delta_emps[...,1:2] +dft[...,1:2].detach().mul(self.stdJ).add(self.meanJ)  )         ],dim=-1)#hyd by atoms by 4
        dft=  pred[:,...,[0,2]] 
        emp=  pred[:,...,[1,3]] 
        return dft,emp
 





class  Ensemb(Module):
    """ Implements ensemble
    """
    def __init__(self,dim=64, lyrs=2,maxpos=100,bands=10, num=4,meanH=4.5,stdH=2.45,meanJ=-0.36538201570510864,stdJ=6.672985553741455):#these are data stats
        super(Ensemb, self).__init__()
        self.nets=torch.nn.ModuleList( [   Member(dim=dim, lyrs=lyrs ,maxpos=maxpos,bands=bands,meanH=meanH,stdH=stdH,meanJ=meanJ,stdJ=stdJ)           for i in range(num)                   ]       )
        self.num=num  
    def forward(self,D,whch ): 
        outsD=[]
        outsE=[] 
        for i in whch: 
            outd,oute=self.nets[i](D)
            outsD.append(  outd.unsqueeze(0)  )
            outsE.append(  oute.unsqueeze(0)  )
        return torch.cat( outsD),torch.cat( outsE)





